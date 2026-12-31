"""Read a recording, describe it in text, and propose what to clean.

Nothing here changes the recording. Every proposal carries the numbers
behind it, so a person can judge it in the review screen.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import mne
import numpy as np

# Channel names that tell us the channel is not scalp EEG.
_TYPE_HINTS = {
    "eog": "eog",
    "heog": "eog",
    "veog": "eog",
    "ecg": "ecg",
    "ekg": "ecg",
    "emg": "emg",
    "resp": "resp",
    "status": "stim",
    "trigger": "stim",
    "stim": "stim",
}
# Thresholds from the PREP pipeline (Bigdely-Shamlo et al., 2015).
AMP_Z = 5.0
AMP_MIN_RATIO = 1.5  # ignore z-scores driven by a very tight spread of channels
HF_Z = 5.0
CORR_MIN = 0.4
CORR_BAD_FRACTION = 0.01
# ICLabel classes that we propose to remove.
ARTIFACT_LABELS = {"eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"}
LABEL_MIN_PROB = 0.8
WINDOW_S = 1.0
LINE_DB = 3.0
MATCHED_FRACTION = 0.8


def load(path: str | Path) -> mne.io.BaseRaw:
    raw = mne.io.read_raw(path, preload=True, verbose="error")
    _guess_types(raw)
    _guess_positions(raw)
    return raw


def _guess_types(raw: mne.io.BaseRaw) -> None:
    eeg = set(mne.pick_types(raw.info, eeg=True))
    changes = {}
    for i, name in enumerate(raw.ch_names):
        if i not in eeg:
            continue
        words = re.split(r"[^a-z]+", name.lower())
        for hint, kind in _TYPE_HINTS.items():
            if hint in words:
                changes[name] = kind
                break
    if changes:
        raw.set_channel_types(changes, on_unit_change="ignore", verbose="error")


# MNE 1.13 renamed the 10-05 template; older versions only have the old name.
_TEMPLATE = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"


def _clean_name(name: str) -> str:
    name = re.sub(r"^eeg[\s_:-]*", "", name.strip(), flags=re.I)
    name = re.sub(r"[-_](ref|avg|le|re|a1|a2|m1|m2)$", "", name, flags=re.I)
    return name.strip(" ._-").lower()


def _guess_positions(raw: mne.io.BaseRaw) -> None:
    """Attach standard 10-05 positions when the file has none."""
    eeg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    if not eeg_names or raw.get_montage() is not None:
        return
    std = mne.channels.make_standard_montage(_TEMPLATE).get_positions()
    lookup = {k.lower(): v for k, v in std["ch_pos"].items()}
    ch_pos = {n: lookup[_clean_name(n)] for n in eeg_names if _clean_name(n) in lookup}
    if len(ch_pos) < 3:
        return
    # Mostly 10-05 names: the rest are extra inputs (BioSemi EXG, mastoids, spare leads), not scalp EEG.
    extra = [n for n in eeg_names if n not in ch_pos]
    if extra and len(ch_pos) >= MATCHED_FRACTION * len(eeg_names):
        raw.set_channel_types(dict.fromkeys(extra, "misc"), on_unit_change="ignore", verbose="error")
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos, nasion=std["nasion"], lpa=std["lpa"], rpa=std["rpa"], coord_frame="head"
    )
    raw.set_montage(montage, on_missing="ignore", verbose="error")


def eeg_names(raw: mne.io.BaseRaw) -> list[str]:
    return [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude=[])]


def positioned(raw: mne.io.BaseRaw) -> set[str]:
    montage = raw.get_montage()
    if montage is None:
        return set()
    pos = montage.get_positions()["ch_pos"]
    return {n for n, p in pos.items() if p is not None and np.all(np.isfinite(p))}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _robust_z(v: np.ndarray) -> np.ndarray:
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return (v - med) / (mad if mad > 0 else np.finfo(float).eps)


def analysis_band(sfreq: float) -> tuple[float, float]:
    return 1.0, min(40.0, sfreq / 2 - 1)


def _spectrum(raw: mne.io.BaseRaw, picks: list[str]) -> tuple[np.ndarray, np.ndarray]:
    sfreq = raw.info["sfreq"]
    spec = raw.compute_psd(picks=picks, fmax=sfreq / 2, n_fft=min(int(sfreq * 2), raw.n_times), verbose="error")
    return spec.get_data(), spec.freqs


def _line_noise(psd: np.ndarray, freqs: np.ndarray) -> dict | None:
    """Find a 50 or 60 Hz peak in the channel-mean spectrum."""
    mean = psd.mean(axis=0)
    best = None
    for f0 in (50.0, 60.0):
        if f0 >= freqs[-1] - 5:
            continue
        peak = mean[np.argmin(np.abs(freqs - f0))]
        side = mean[(np.abs(freqs - f0) >= 2) & (np.abs(freqs - f0) <= 5)]
        db = 10 * np.log10(peak / np.median(side))
        if db > LINE_DB and (best is None or db > best["db"]):
            best = {"freq": f0, "db": round(float(db), 1)}
    return best


def _hf_ratio(psd: np.ndarray, freqs: np.ndarray) -> np.ndarray | None:
    """Power above 50 Hz over power in 1-40 Hz, with line harmonics left out."""
    near_line = np.zeros_like(freqs, dtype=bool)
    for f0 in (50.0, 60.0):
        near_line |= np.abs((freqs + f0 / 2) % f0 - f0 / 2) < 2
    high = (freqs >= 50) & ~near_line
    if high.sum() < 5:
        return None
    low = (freqs >= 1) & (freqs <= 40)
    return psd[:, high].mean(axis=1) / psd[:, low].mean(axis=1)


def channel_proposals(names: list[str], band: mne.io.BaseRaw, hf: np.ndarray | None) -> tuple[list[dict], dict]:
    """Flag flat, loud, noisy and uncorrelated EEG channels."""
    x = band.get_data(picks=names)
    # Robust amplitude (IQR scaled to a standard deviation), so brief artifacts do not dominate.
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    std = 0.7413 * (q75 - q25)
    metrics: dict[str, dict] = {n: {"std_uv": round(float(s * 1e6), 2)} for n, s in zip(names, std, strict=True)}
    reasons: dict[str, list[str]] = {n: [] for n in names}

    med = np.median(std)
    for n, s in zip(names, std, strict=True):
        if s < max(1e-7, 0.01 * med):
            reasons[n].append(f"Flat: {s * 1e6:.2f} µV typical amplitude.")

    live = [i for i, n in enumerate(names) if not reasons[n]]
    if len(live) >= 4:
        z_amp = _robust_z(np.log(std[live]))
        for i, z in zip(live, z_amp, strict=True):
            metrics[names[i]]["amp_z"] = round(float(z), 1)
            if z > AMP_Z and std[i] / med > AMP_MIN_RATIO:
                reasons[names[i]].append(
                    f"Amplitude {std[i] / med:.1f}× the median channel (robust z {z:.1f}, limit {AMP_Z:g})."
                )

        sfreq = band.info["sfreq"]
        if hf is not None:
            for i, z in zip(live, _robust_z(np.log(hf[live])), strict=True):
                metrics[names[i]]["hf_z"] = round(float(z), 1)
                if z > HF_Z:
                    reasons[names[i]].append(f"High-frequency noise above 50 Hz (robust z {z:.1f}, limit {HF_Z:g}).")

        win = int(WINDOW_S * sfreq)
        n_win = x.shape[1] // win
        if n_win:
            seg = x[live, : n_win * win].reshape(len(live), n_win, win).transpose(1, 0, 2)
            low = np.zeros((n_win, len(live)), dtype=bool)
            for w in range(n_win):
                c = np.abs(np.corrcoef(seg[w]))
                np.fill_diagonal(c, 0)
                low[w] = np.nan_to_num(c).max(axis=1) < CORR_MIN
            frac = low.mean(axis=0)
            # When most channels fail, the montage is too sparse for this test, so it flags nothing.
            usable = (frac > CORR_BAD_FRACTION).mean() <= 0.5
            for i, f in zip(live, frac, strict=True):
                metrics[names[i]]["low_corr_fraction"] = round(float(f), 3)
                if usable and f > CORR_BAD_FRACTION:
                    reasons[names[i]].append(
                        f"Weak link to every other channel in {f:.1%} of 1-s windows "
                        f"(max |r| < {CORR_MIN:g}; limit {CORR_BAD_FRACTION:.0%})."
                    )

    proposals = [{"name": n, "reasons": r} for n, r in reasons.items() if r]
    return proposals, metrics


def window_ptp(band: mne.io.BaseRaw) -> np.ndarray:
    """Peak-to-peak amplitude per 1-s window and EEG channel, in volts."""
    x = band.get_data(picks=eeg_names(band))
    win = int(WINDOW_S * band.info["sfreq"])
    n_win = x.shape[1] // win
    ptp = np.ptp(x[:, : n_win * win].reshape(x.shape[0], n_win, win), axis=2).T
    tail = x[:, n_win * win :]
    if tail.shape[1] >= win // 2:  # a last part-window of at least half a second still counts
        ptp = np.vstack([ptp, np.ptp(tail, axis=1)])
    return ptp


def rejection_threshold(x: mne.io.BaseRaw) -> float:
    """Global peak-to-peak limit from Autoreject (Jas et al., 2017), in volts."""
    from autoreject import get_rejection_threshold

    epochs = mne.make_fixed_length_epochs(x, WINDOW_S, preload=True, verbose="error")
    return float(get_rejection_threshold(epochs, ch_types="eeg", random_state=0, verbose=False)["eeg"])


def segments_over(ptp: np.ndarray, names: list[str], threshold: float, end: float = np.inf) -> list[dict]:
    """Merge runs of 1-s windows whose worst channel passes the threshold. No segment goes past `end`, in s."""
    if not names or not len(ptp):
        return []
    over = ptp.max(axis=1) > threshold
    segments, w = [], 0
    while w < len(over):
        if not over[w]:
            w += 1
            continue
        start = w
        while w < len(over) and over[w]:
            w += 1
        block = ptp[start:w]
        worst = np.unravel_index(block.argmax(), block.shape)
        segments.append(
            {
                "onset": start * WINDOW_S,
                "duration": min(w * WINDOW_S, end) - start * WINDOW_S,
                "source": "auto",
                "reason": f"{block.max() * 1e6:.0f} µV peak-to-peak on {names[worst[1]]} "
                f"(limit {threshold * 1e6:.0f} µV).",
            }
        )
    return segments


def propose_segments(
    band: mne.io.BaseRaw, bads: list[str], ica=None, exclude=(), threshold: float | None = None
) -> tuple[list[dict], float]:
    """Find artifact windows in the good channels, after ICA when one is given.

    Running this after ICA means blinks are corrected by ICA instead of cut out.
    Returns the segments and the threshold in volts (Autoreject's when none is given).
    """
    good = [n for n in eeg_names(band) if n not in set(bads)]
    if len(good) < 2:
        return [], threshold or float("inf")
    # The export is average-referenced, so the search is too, with or without ICA.
    x = band.copy().pick(good).set_eeg_reference("average", verbose="error")
    if ica is not None:
        ica.apply(x, exclude=list(exclude), verbose="error")
    ptp = window_ptp(x)
    if threshold is None:
        threshold = rejection_threshold(x) if len(ptp) >= 10 else float("inf")
    return segments_over(ptp, good, threshold, x.n_times / x.info["sfreq"]), threshold


def clip_segments(segments: list[dict], end: float) -> list[dict]:
    """Cut segments at the recording end, in s, and drop the ones that start after it."""
    out = []
    for s in segments:
        stop = min(s["onset"] + s["duration"], end)
        if stop > s["onset"]:
            out.append(s | {"duration": stop - s["onset"]})
    return out


def bad_seconds(segments: list[dict]) -> float:
    """Seconds inside at least one segment, so overlaps count once."""
    total, reach = 0.0, -np.inf
    for s in sorted(segments, key=lambda s: s["onset"]):
        stop = s["onset"] + s["duration"]
        total += max(0.0, stop - max(s["onset"], reach))
        reach = max(reach, stop)
    return total


def file_segments(raw: mne.io.BaseRaw) -> list[dict]:
    """BAD annotations already in the file, counted from the first sample."""
    return [
        {
            "onset": float(o) - raw.first_time,
            "duration": float(d),
            "source": "file",
            "reason": f"Marked in file as {desc}.",
        }
        for o, d, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description, strict=True)
        if desc.upper().startswith("BAD")
    ]


def fingerprint(path: str | Path, raw: mne.io.BaseRaw, line: dict | None, digest: str) -> dict:
    """A text-only summary. It holds no signal samples."""
    types: dict[str, int] = {}
    for kind in raw.get_channel_types():
        types[kind] = types.get(kind, 0) + 1
    eeg = eeg_names(raw)
    pos = positioned(raw)
    events: dict[str, int] = {}
    for d in raw.annotations.description:
        events[d] = events.get(d, 0) + 1
    path = Path(path)
    return {
        "file": path.name,
        "format": path.suffix.lstrip(".").lower(),
        "sha256": digest,
        "duration_s": round(float(raw.times[-1] + 1 / raw.info["sfreq"]), 2),
        "sfreq": raw.info["sfreq"],
        "channel_types": types,
        "eeg_channels": eeg,
        "positions": {"matched": len(pos & set(eeg)), "eeg": len(eeg)},
        "recorded_filters": {"highpass": raw.info["highpass"], "lowpass": raw.info["lowpass"]},
        "line_noise": line,
        "annotations": events,
    }


def analyze(path: str | Path, raw: mne.io.BaseRaw) -> dict:
    """Return the fingerprint, the proposals, and the arrays the UI needs."""
    names = eeg_names(raw)
    if len(names) < 2:
        raise ValueError("This file has fewer than 2 EEG channels. Review needs at least 2.")
    band = raw.copy().pick(names).filter(*analysis_band(raw.info["sfreq"]), verbose="error")
    psd, freqs = _spectrum(raw, names)
    line = _line_noise(psd, freqs)
    channels, metrics = channel_proposals(names, band, _hf_ratio(psd, freqs))
    segments, threshold = propose_segments(band, [c["name"] for c in channels])
    nyq = raw.info["sfreq"] / 2
    notch = [f * k for k in range(1, 6) if (f := (line or {}).get("freq")) and f * k < nyq - 1]
    return {
        "fingerprint": fingerprint(path, raw, line, sha256(path)),
        "channels": channels,
        "metrics": metrics,
        "segments": file_segments(raw) + segments,
        "threshold_uv": round(threshold * 1e6, 1) if np.isfinite(threshold) else None,
        "filters": {"l_freq": 0.1, "h_freq": None, "notch": notch},
        "band": band,
    }
