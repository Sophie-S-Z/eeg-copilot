"""Fit ICA, apply the reviewed decisions, and write the outputs."""

from __future__ import annotations

import html
import json
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np
from mne.preprocessing import ICA
from scipy.signal import welch

from . import __version__
from .detect import ARTIFACT_LABELS, LABEL_MIN_PROB, bad_seconds, clip_segments, eeg_names, positioned

ICA_SEED = 97
ICA_MAX_COMPONENTS = 30
ICA_REJECT_UV = 500.0  # windows this large are left out of the ICA fit only
# ICA looks at samples, not their order, so every k-th sample is enough to fit it.
ICA_MAX_SAMPLES = 60_000
VARIANCE_S = 120.0
ICA_MIN_S = 30.0
PSD_BAND = (1.0, 45.0)


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def ica_input(raw: mne.io.BaseRaw, bads: list[str]) -> mne.io.BaseRaw:
    """The copy ICA sees: good EEG, 1 Hz high-pass, average reference, file BAD marks kept."""
    names = [n for n in eeg_names(raw) if n not in bads]
    x = raw.copy().pick(names)
    x.filter(1.0, min(100.0, raw.info["sfreq"] / 2 - 1), verbose="error")
    return x.set_eeg_reference("average", verbose="error")


def fit_ica(raw: mne.io.BaseRaw, bads: list[str], seed: int = ICA_SEED):
    x = ica_input(raw, bads)
    # A stable fit needs about 20 samples per squared component (Onton & Makeig, 2006).
    n = min(len(x.ch_names) - 1, ICA_MAX_COMPONENTS, int(np.sqrt(x.n_times / 20)))
    if n < 2 or x.times[-1] < ICA_MIN_S:
        raise ValueError(f"ICA needs at least 3 good EEG channels and {ICA_MIN_S:.0f} s of data.")
    ica = ICA(
        n_components=n,
        method="picard",
        fit_params={"ortho": False, "extended": True},
        random_state=seed,
        max_iter="auto",
    )
    decim = max(1, round(x.n_times / ICA_MAX_SAMPLES))
    try:
        ica.fit(x, reject={"eeg": ICA_REJECT_UV * 1e-6}, decim=decim, reject_by_annotation=True, verbose="error")
    except RuntimeError as e:  # MNE raises this when every window passes the limit
        raise ValueError(f"ICA found no window under {ICA_REJECT_UV:.0f} µV to learn from.") from e
    return ica, x


def ica_record(ica: ICA, comps: list[dict]) -> dict:
    """What the log stores about ICA, with the proposed components excluded."""
    return {
        "n_components": int(ica.n_components_),
        "method": "picard (extended infomax)",
        "random_state": ICA_SEED,
        "fit_reject_uv": ICA_REJECT_UV,
        "exclude": [c["index"] for c in comps if c["reasons"]],
    }


def describe_components(raw: mne.io.BaseRaw, ica: ICA, x: mne.io.BaseRaw) -> list[dict]:
    """Label each component and propose the artifacts for removal."""
    labels = probs = None
    if set(ica.ch_names) <= positioned(raw):
        from mne_icalabel import label_components

        try:
            out = label_components(x, ica, method="iclabel")
            labels, probs = out["labels"], out["y_pred_proba"]
        except Exception:  # ICLabel rejects some inputs, for example very low sampling rates
            labels = probs = None

    eog_hits: dict[int, float] = {}
    eog = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=False, eog=True)]
    if eog:
        with_eog = (
            raw.copy().pick(ica.ch_names + eog).filter(1.0, min(40.0, raw.info["sfreq"] / 2 - 1), verbose="error")
        )
        idx, scores = ica.find_bads_eog(with_eog, ch_name=eog, verbose="error")
        peak = np.max(np.abs(np.atleast_2d(scores)), axis=0)
        eog_hits = {int(i): float(peak[i]) for i in idx}

    sources = ica.get_sources(x).get_data(reject_by_annotation="omit")
    freqs, power = welch(sources, fs=x.info["sfreq"], nperseg=min(sources.shape[1], int(2 * x.info["sfreq"])))
    keep = (freqs >= PSD_BAND[0]) & (freqs <= PSD_BAND[1])
    logp = np.log10(power[:, keep] + np.finfo(float).tiny)

    sample = x.copy().crop(0, min(VARIANCE_S, x.times[-1]))  # variance shares, quick to estimate
    comps = []
    for i in range(ica.n_components_):
        reasons = []
        if labels is not None and labels[i] in ARTIFACT_LABELS and probs[i] >= LABEL_MIN_PROB:
            reasons.append(f"ICLabel: {labels[i]} ({probs[i]:.0%}, limit {LABEL_MIN_PROB:.0%}).")
        if i in eog_hits:
            reasons.append(f"Follows the EOG channel (|r| {eog_hits[i]:.2f}).")
        row = logp[i]
        span = np.ptp(row) or 1.0
        comps.append(
            {
                "index": i,
                "label": labels[i] if labels is not None else None,
                "prob": round(float(probs[i]), 3) if labels is not None else None,
                "variance": round(float(ica.get_explained_variance_ratio(sample, components=[i])["eeg"]), 4),
                "reasons": reasons,
                "psd": [round(float(v), 3) for v in (row - row.min()) / span],
            }
        )
    return comps


def apply(raw: mne.io.BaseRaw, decisions: dict, ica: ICA | None) -> mne.io.BaseRaw:
    """Return a cleaned copy. The order: filter, reference, ICA, interpolate."""
    out = raw.copy()
    out.info["bads"] = list(decisions["bad_channels"])
    # The review decides every BAD mark, including the ones that came with the file.
    ann = out.annotations
    ann.delete([i for i, d in enumerate(ann.description) if d.upper().startswith("BAD")])
    end = out.n_times / out.info["sfreq"]
    segs = clip_segments(decisions["segments"], end)
    if bad_seconds(segs) >= end - 1 / out.info["sfreq"]:
        raise ValueError("Every second is marked bad. Keep some data to export.")
    if segs:  # MNE keeps annotation onsets relative to the first sample time
        ann.append([s["onset"] + out.first_time for s in segs], [s["duration"] for s in segs], "BAD_copilot")
    f = decisions["filters"]
    if f["notch"]:
        out.notch_filter(f["notch"], picks="eeg", verbose="error")
    if f["l_freq"] or f["h_freq"]:
        out.filter(f["l_freq"], f["h_freq"], picks="eeg", verbose="error")
    if len(out.info["bads"]) >= len(eeg_names(out)):
        raise ValueError("Every EEG channel is marked bad. Keep at least one to export.")
    out.set_eeg_reference("average", verbose="error")
    if ica is not None:
        ica.apply(out, exclude=decisions["ica"]["exclude"], verbose="error")
    if decisions["interpolate"] and out.info["bads"] and set(out.info["bads"]) <= positioned(out):
        out.interpolate_bads(reset_bads=True, verbose="error")
        out.set_eeg_reference("average", verbose="error")
    return out


_ENTITY = re.compile(r"(?:^|_)(sub|ses|task)-([a-zA-Z0-9]+)")
_BIDS_TYPES = {"stim": "TRIG", "bio": "MISC"}


def _layout(path: Path, out_dir: Path) -> tuple[str, Path, dict]:
    """File stem, folder and BIDS entities. A BIDS-named input gets the sub-*/ses-*/eeg folders."""
    stem = re.sub(r"_eeg$", "", path.name.split(".")[0])
    ents = dict(_ENTITY.findall(stem))
    if "sub" not in ents or "task" not in ents:
        return stem, out_dir, ents
    folder = out_dir / f"sub-{ents['sub']}"
    if "ses" in ents:
        folder /= f"ses-{ents['ses']}"
    return stem, folder / "eeg", ents


def _channels_tsv(clean: mne.io.BaseRaw, decisions: dict, reasons: dict) -> str:
    rows = ["name\ttype\tunits\tstatus\tstatus_description"]
    bads = set(decisions["bad_channels"])
    for name, kind in zip(clean.ch_names, clean.get_channel_types(), strict=True):
        unit = "V" if kind in ("eeg", "eog", "ecg", "emg") else "n/a"
        kind = _BIDS_TYPES.get(kind, kind.upper())
        if name not in bads:
            rows.append(f"{name}\t{kind}\t{unit}\tgood\tn/a")
            continue
        why = " ".join(reasons.get(name, [])) or "Marked bad in review."
        if name not in clean.info["bads"]:
            why = f"Interpolated. {why}"
        rows.append(f"{name}\t{kind}\t{unit}\tbad\t{why}")
    return "\n".join(rows) + "\n"


def _sidecar(raw: mne.io.BaseRaw, decisions: dict, task: str) -> dict:
    f = decisions["filters"]
    filters = {k: v for k, v in {"HighPass": f["l_freq"], "LowPass": f["h_freq"], "Notch": f["notch"]}.items() if v}
    return {
        "TaskName": task,
        "Description": "Cleaned with eeg-copilot after review. Decisions and reasons are in the desc-copilot log.",
        "SamplingFrequency": raw.info["sfreq"],
        "EEGReference": "average",
        "SoftwareFilters": {"FIR (MNE-Python, zero-phase)": filters} if filters else "n/a",
        "PowerLineFrequency": (f["notch"] or ["n/a"])[0],
        "RecordingDuration": round(float(raw.times[-1]), 3),
    }


def _summary_html(decisions: dict, fp: dict, reasons: dict, comps: list[dict] | None) -> str:
    esc = html.escape
    bad_rows = (
        "".join(
            f"<tr><td>{esc(c)}</td><td>{esc(' '.join(reasons.get(c, [])) or 'Marked in review.')}</td></tr>"
            for c in decisions["bad_channels"]
        )
        or "<tr><td colspan=2>None</td></tr>"
    )
    seg_s = bad_seconds(decisions["segments"])
    ica = decisions["ica"]
    removed = ""
    if ica and comps:
        removed = (
            "".join(
                f"<tr><td>IC{c['index']:02d}</td><td>{esc(c['label'] or 'unlabeled')}</td>"
                f"<td>{c['variance']:.1%}</td></tr>"
                for c in comps
                if c["index"] in ica["exclude"]
            )
            or "<tr><td colspan=3>None</td></tr>"
        )
        head = "<tr><th>Component</th><th>Label</th><th>Variance</th></tr>"
        removed = f"<h4>Removed components</h4><table>{head}{removed}</table>"
    return (
        f"<p>{esc(fp['file'])}: {fp['duration_s']} s at {fp['sfreq']:g} Hz. "
        f"SHA-256 {fp['sha256'][:16]}…</p>"
        f"<h4>Bad channels</h4><table><tr><th>Channel</th><th>Reason</th></tr>{bad_rows}</table>"
        f"<p>{plural(len(decisions['segments']), 'bad segment')}, {seg_s:.0f} s "
        f"({seg_s / max(fp['duration_s'], 1e-9):.1%} of the recording).</p>{removed}"
    )


def export(
    path: str | Path,
    raw: mne.io.BaseRaw,
    decisions: dict,
    ica: ICA | None,
    out_dir: str | Path,
    fp: dict,
    proposals: dict,
    comps: list[dict] | None = None,
) -> dict[str, str]:
    """Write cleaned data, channel status, the decision record and a report."""
    path, out_dir = Path(path), Path(out_dir)
    stem, folder, ents = _layout(path, out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    clean = apply(raw, decisions, ica)
    reasons = {c["name"]: c["reasons"] for c in proposals.get("channels", [])}
    files = {
        "data": folder / f"{stem}_desc-clean_eeg.vhdr",
        "channels": folder / f"{stem}_desc-clean_channels.tsv",
        "sidecar": folder / f"{stem}_desc-clean_eeg.json",
        "record": folder / f"{stem}_desc-copilot_log.json",
        "report": folder / f"{stem}_desc-copilot_report.html",
    }
    with warnings.catch_warnings():  # pybv warns that trigger and misc channels have no voltage unit
        warnings.simplefilter("ignore", UserWarning)
        mne.export.export_raw(files["data"], clean, fmt="brainvision", overwrite=True, verbose="error")
    files["channels"].write_text(_channels_tsv(clean, decisions, reasons))
    files["channels"].with_suffix(".json").write_text(
        json.dumps(
            {"Description": "Channel status after review. status_description gives the reason for each bad channel."},
            indent=2,
        )
    )
    files["sidecar"].write_text(json.dumps(_sidecar(clean, decisions, ents.get("task", "n/a")), indent=2))
    if ica is not None:
        files["ica"] = folder / f"{stem}_desc-copilot_ica.fif"
        ica.save(files["ica"], overwrite=True, verbose="error")

    # The log, report and ICA are not BIDS file types, so the validator is told to skip them.
    ignore = out_dir / ".bidsignore"
    if not ignore.exists():
        ignore.write_text("*_desc-copilot_*\n")
    readme = out_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            "# eeg-copilot derivatives\n\nEEG cleaned with eeg-copilot "
            "(https://github.com/Sophie-S-Z/eeg-copilot). Each recording has a `desc-copilot_log.json` "
            "with every decision and its reason, and a `desc-copilot_report.html`.\n"
        )
    description = out_dir / "dataset_description.json"
    if not description.exists():
        description.write_text(
            json.dumps(
                {
                    "Name": "eeg-copilot cleaned EEG",
                    "BIDSVersion": "1.10.0",
                    "DatasetType": "derivative",
                    "GeneratedBy": [
                        {
                            "Name": "eeg-copilot",
                            "Version": __version__,
                            "CodeURL": "https://github.com/Sophie-S-Z/eeg-copilot",
                        }
                    ],
                },
                indent=2,
            )
        )

    files["record"].write_text(
        json.dumps(
            {
                "software": {"eeg-copilot": __version__, "mne": mne.__version__, "numpy": np.__version__},
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "input": {"file": fp["file"], "sha256": fp["sha256"]},
                "decisions": decisions,
                "proposals": {
                    k: proposals[k] for k in ("channels", "segments", "threshold_uv", "filters") if k in proposals
                }
                | {"components": proposals.get("components") or [c["index"] for c in comps or [] if c["reasons"]]},
                "fingerprint": fp,
            },
            indent=2,
        )
    )

    report = mne.Report(title=f"eeg-copilot: {fp['file']}", verbose="error")
    report.add_html(_summary_html(decisions, fp, reasons, comps), title="Decisions")
    before = raw.copy()
    before.info["bads"] = list(decisions["bad_channels"])
    report.add_raw(before, title="Before", psd=True, butterfly=False)
    report.add_raw(clean, title="After", psd=True, butterfly=False)
    if ica is not None and decisions["ica"]["exclude"]:
        x = ica_input(raw, decisions["bad_channels"])
        report.add_ica(ica, title="Removed components", inst=x, picks=decisions["ica"]["exclude"])
    report.save(files["report"], overwrite=True, open_browser=False, verbose="error")
    return {k: str(v) for k, v in files.items()}
