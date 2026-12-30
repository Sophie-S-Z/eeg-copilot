import http.client
import json
import threading

import mne
import numpy as np
import pytest

from eegcopilot import detect, pipeline
from eegcopilot.cli import main
from eegcopilot.server import Session, serve

SFREQ = 250.0
NAMES = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "Oz",
    "O2",
]


@pytest.fixture(scope="session")
def recording(tmp_path_factory):
    """60 s of mixed sources with one flat channel, one noisy channel and one big artifact."""
    rng = np.random.default_rng(0)
    n = int(60 * SFREQ)
    t = np.arange(n) / SFREQ
    sources = np.vstack([np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (6, 10, 13, 20)])
    sources = np.vstack([sources, np.cumsum(rng.standard_normal((2, n)), axis=1) / 30])
    x = rng.standard_normal((len(NAMES), sources.shape[0])) @ sources * 10e-6
    x += rng.standard_normal(x.shape) * 2e-6
    x[NAMES.index("T7")] = rng.standard_normal(n) * 1e-9  # flat
    x[NAMES.index("P8")] += rng.standard_normal(n) * 60e-6  # broadband noise
    x[:, int(30 * SFREQ) : int(31 * SFREQ)] += 5e-3  # movement artifact on every channel
    raw = mne.io.RawArray(x, mne.create_info(NAMES, SFREQ, "eeg"), verbose="error")
    path = tmp_path_factory.mktemp("data") / "sub-01_task-rest_eeg.fif"
    raw.save(path, verbose="error")
    return path


def test_load_guesses_positions_for_unplaced_channels(recording):
    raw = detect.load(recording)
    assert detect.positioned(raw) == set(NAMES)


def test_proposes_flat_and_noisy_channels_only(recording):
    raw = detect.load(recording)
    a = detect.analyze(recording, raw)
    bad = {c["name"] for c in a["channels"]}
    assert {"T7", "P8"} <= bad
    assert len(bad) <= 3
    assert all(c["reasons"] for c in a["channels"])
    assert "sha256" in a["fingerprint"] and "data" not in a["fingerprint"]


def test_proposes_the_artifact_segment(recording):
    raw = detect.load(recording)
    a = detect.analyze(recording, raw)
    assert any(s["onset"] <= 30 < s["onset"] + s["duration"] for s in a["segments"])
    assert sum(s["duration"] for s in a["segments"]) < 0.25 * 60


def test_segments_over_merges_consecutive_windows():
    ptp = np.array([[1, 1], [5, 1], [5, 6], [1, 1], [9, 1]], dtype=float)
    segs = detect.segments_over(ptp, ["A", "B"], 4.0)
    assert [(s["onset"], s["duration"]) for s in segs] == [(1.0, 2.0), (4.0, 1.0)]
    assert " on B " in segs[0]["reason"]


def test_run_then_replay_gives_the_same_data(recording, tmp_path, capsys):
    out1, out2 = tmp_path / "first", tmp_path / "second"
    main(["run", str(recording), "--out", str(out1)])
    out1, out2 = out1 / "sub-01" / "eeg", out2 / "sub-01" / "eeg"  # BIDS folders for a BIDS-named input
    log = out1 / "sub-01_task-rest_desc-copilot_log.json"
    record = json.loads(log.read_text())
    assert record["input"]["sha256"] == detect.sha256(recording)
    assert {"T7", "P8"} <= set(record["decisions"]["bad_channels"])
    for suffix in (
        "desc-clean_eeg.vhdr",
        "desc-clean_channels.tsv",
        "desc-clean_eeg.json",
        "desc-copilot_report.html",
        "desc-copilot_ica.fif",
    ):
        assert (out1 / f"sub-01_task-rest_{suffix}").exists()
    tsv = (out1 / "sub-01_task-rest_desc-clean_channels.tsv").read_text()
    assert "T7\tEEG\tV\tbad\tInterpolated." in tsv

    assert (tmp_path / "first" / "dataset_description.json").exists()
    main(["run", str(recording), "--decisions", str(log), "--out", str(out2.parents[1])])
    a = mne.io.read_raw_brainvision(out1 / "sub-01_task-rest_desc-clean_eeg.vhdr", verbose="error").get_data()
    b = mne.io.read_raw_brainvision(out2 / "sub-01_task-rest_desc-clean_eeg.vhdr", verbose="error").get_data()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)  # volts; replay matches to rounding


def test_replay_refuses_a_different_file(recording, tmp_path):
    main(["run", str(recording), "--out", str(tmp_path), "--no-ica"])
    log = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_desc-copilot_log.json"
    other = tmp_path / "other_eeg.fif"
    raw = mne.io.read_raw_fif(recording, preload=True, verbose="error")
    raw._data[0] += 1e-6
    raw.save(other, verbose="error")
    with pytest.raises(SystemExit, match="not the file"):
        main(["run", str(other), "--decisions", str(log), "--out", str(tmp_path / "x")])


def test_apply_removes_selected_components(recording):
    raw = detect.load(recording)
    a = detect.analyze(recording, raw)
    bads = [c["name"] for c in a["channels"]]
    ica, x = pipeline.fit_ica(raw, bads)
    comps = pipeline.describe_components(raw, ica, x)
    assert len(comps) == ica.n_components_ and all(len(c["psd"]) > 10 for c in comps)
    base = {"bad_channels": bads, "segments": a["segments"], "filters": a["filters"], "interpolate": True}
    keep = pipeline.apply(raw, base | {"ica": {"exclude": []}}, ica).get_data()
    drop = pipeline.apply(raw, base | {"ica": {"exclude": [0]}}, ica).get_data()
    assert not np.allclose(keep, drop)


@pytest.fixture(scope="module")
def server(recording, tmp_path_factory):
    session = Session(recording, tmp_path_factory.mktemp("out"))
    httpd = serve(session)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield session, httpd.server_address[1]
    httpd.shutdown()


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Content-Type": "application/json"} | (headers or {})
    conn.request(method, path, json.dumps(body) if body is not None else None, h)
    res = conn.getresponse()
    return res.status, res.read()


def test_server_flow(server):
    session, port = server
    status, body = _request(port, "GET", "/api/state")
    assert status == 200 and json.loads(body)["fingerprint"]["file"].endswith(".fif")

    status, body = _request(port, "GET", "/api/signal?start=0&dur=10&view=raw")
    sig = json.loads(body)
    assert status == 200 and len(sig["names"]) == len(NAMES)

    status, _ = _request(port, "POST", "/api/ica", {})
    assert status == 200 and session.ica is not None
    status, body = _request(port, "GET", "/api/topomap/0")
    assert status == 200 and body.startswith(b"\x89PNG")
    status, _ = _request(port, "GET", "/api/signal?start=5&dur=10&view=clean")
    assert status == 200

    # Changing the channels throws the ICA away, because it was fit without them.
    status, body = _request(port, "POST", "/api/decisions", {"bad_channels": ["T7"]})
    state = json.loads(body)
    assert status == 200 and state["components"] is None and state["decisions"]["bad_channels"] == ["T7"]

    status, body = _request(port, "POST", "/api/decisions", {"threshold_uv": 100000})
    assert json.loads(body)["decisions"]["threshold_uv"] == 100000
    assert [s for s in json.loads(body)["decisions"]["segments"] if s["source"] == "auto"] == []

    status, body = _request(port, "POST", "/api/export", {})
    assert status == 200 and json.loads(body)["exported"]["data"].endswith(".vhdr")
    status, body = _request(port, "GET", "/report")
    assert status == 200 and b"<html" in body[:2000].lower()


def test_server_refuses_foreign_hosts_and_forms(server):
    _, port = server
    status, _ = _request(port, "GET", "/api/state", headers={"Host": "evil.example"})
    assert status == 403
    status, _ = _request(port, "POST", "/api/export", {}, headers={"Content-Type": "text/plain"})
    assert status == 415
    status, _ = _request(port, "GET", "/../pyproject.toml")
    assert status == 404


def test_file_marks_keep_their_time_and_follow_the_review():
    """A file mark at 5 s stays at 5 s when the data does not start at sample 0, and the review can drop it."""
    rng = np.random.default_rng(1)
    info = mne.create_info(NAMES, 100.0, "eeg")
    raw = mne.io.RawArray(rng.standard_normal((len(NAMES), 3000)) * 1e-5, info, first_samp=1000, verbose="error")
    raw.set_annotations(mne.Annotations([5], [2], ["BAD_file"]))  # no meas_date: counted from the first sample
    (seg,) = detect.file_segments(raw)
    assert seg["onset"] == pytest.approx(5.0)

    filters = {"l_freq": None, "h_freq": None, "notch": []}
    base = {"bad_channels": [], "filters": filters, "interpolate": False, "ica": None}
    kept = pipeline.apply(raw, base | {"segments": [seg]}, None)
    assert list(kept.annotations.description) == ["BAD_copilot"]
    start = kept.annotations.onset[0] - kept.first_time
    assert start == pytest.approx(5.0)
    assert np.isnan(kept.get_data(reject_by_annotation="NaN")[0, 550])
    dropped = pipeline.apply(raw, base | {"segments": []}, None)
    assert len(dropped.annotations) == 0
