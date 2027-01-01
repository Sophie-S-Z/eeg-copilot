import http.client
import json
import sys
import threading
import time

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


_GRADIENT = np.linspace(0.5, 1.5, len(NAMES))[
    :, None
]  # not equal on every channel, so it survives the average reference


def _mixed(seconds: float, seed: int = 2) -> mne.io.RawArray:
    """Random mixed sources on every channel, as a quick stand-in for EEG."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * SFREQ))
    x = rng.standard_normal((len(NAMES), 4)) @ rng.standard_normal((4, n)) * 10e-6
    x += rng.standard_normal(x.shape) * 2e-6
    return mne.io.RawArray(x, mne.create_info(NAMES, SFREQ, "eeg"), verbose="error")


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
    x[:, int(30 * SFREQ) : int(31 * SFREQ)] += 5e-3 * _GRADIENT  # movement artifact, larger at the back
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


def test_run_then_replay_gives_the_same_data(recording, tmp_path):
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


def test_an_artifact_in_the_last_part_second_still_exports(tmp_path):
    raw = _mixed(60.6)
    raw._data[:, -100:] += 2e-3 * _GRADIENT
    path = tmp_path / "tail_eeg.fif"
    raw.save(path, verbose="error")
    main(["run", str(path), "--out", str(tmp_path / "out"), "--no-ica"])
    log = json.loads((tmp_path / "out" / "tail_desc-copilot_log.json").read_text())
    last = log["decisions"]["segments"][-1]
    assert last["onset"] + last["duration"] == pytest.approx(60.6)

    # A segment drawn past the end is cut at the end too.
    session = Session(path, tmp_path / "review")
    session.update({"segments": [{"onset": 59.0, "duration": 10.0}]})
    assert session.decisions["segments"][0]["duration"] == pytest.approx(1.6)
    session.export()


def test_segment_search_uses_the_export_reference():
    """The export is average-referenced, so a burst that is equal on every channel is not an artifact in it."""
    raw = _mixed(60)
    raw._data[:, int(20 * SFREQ) : int(21 * SFREQ)] += 5e-3
    band = raw.copy().filter(1.0, 40.0, verbose="error")
    before, _ = detect.propose_segments(band, [], threshold=400e-6)
    ica, _ = pipeline.fit_ica(raw, [])
    after, _ = detect.propose_segments(band, [], ica, [], threshold=400e-6)
    assert before == after == []


def test_overlapping_segments_count_once(server):
    session, port = server
    segs = [{"onset": 0, "duration": 10}, {"onset": 5, "duration": 10}]
    status, body = _request(port, "POST", "/api/decisions", {"segments": segs})
    assert status == 200 and json.loads(body)["bad_seconds"] == pytest.approx(15.0)
    report = pipeline._summary_html(session.decisions, session.fp, {}, None)
    assert "15 s (25.0% of the recording)" in report


@pytest.mark.parametrize(
    "change",
    [
        {"threshold_uv": -5},
        {"threshold_uv": 0},
        {"segments": [{"onset": -50, "duration": 1e9}]},
        {"segments": [{"onset": 70, "duration": 1}]},
        {"segments": [{"onset": 1, "duration": float("nan")}]},
        {"filters": {"l_freq": 40, "h_freq": 1, "notch": []}},
        {"filters": {"l_freq": 1, "h_freq": 500, "notch": []}},
        {"filters": {"l_freq": None, "h_freq": None, "notch": [-50]}},
    ],
)
def test_bad_decisions_get_a_clear_400(server, change):
    session, port = server
    before = json.dumps(session.decisions)
    status, body = _request(port, "POST", "/api/decisions", change)
    assert status == 400 and "Could not apply that change" in json.loads(body)["error"]
    assert json.dumps(session.decisions) == before


def test_signal_answers_during_a_slow_second_opinion(server, monkeypatch):
    planner = pytest.importorskip("eegcopilot.planner")
    _, port = server
    monkeypatch.setattr(planner, "review", lambda ctx: (time.sleep(3), {"summary": "ok", "notes": []})[1])
    slow = threading.Thread(target=_request, args=(port, "POST", "/api/review", {}))
    slow.start()
    time.sleep(0.3)
    t = time.monotonic()
    status, _ = _request(port, "GET", "/api/signal?start=0&dur=10&view=raw")
    assert status == 200 and time.monotonic() - t < 1.0
    slow.join()
    status, body = _request(port, "GET", "/api/state")
    assert json.loads(body)["review"]["summary"] == "ok"


def test_second_opinion_without_the_extra_says_how_to_install(server, monkeypatch):
    import eegcopilot

    _, port = server
    monkeypatch.delattr(eegcopilot, "planner", raising=False)
    monkeypatch.setitem(sys.modules, "eegcopilot.planner", None)
    status, body = _request(port, "POST", "/api/review", {})
    assert status == 502 and "pip install" in json.loads(body)["error"]


def _wait_for(check, timeout=10.0):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


def test_review_screen_marks_channels_and_draws_segments(recording, tmp_path):
    """In a real browser: click a channel name beside the traces, then drag across them to add a segment."""
    sync_api = pytest.importorskip("playwright.sync_api")
    session = Session(recording, tmp_path)
    httpd = serve(session)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    errors = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda e: errors.append(e))
        page.goto(f"http://127.0.0.1:{httpd.server_address[1]}/")
        page.wait_for_function("document.querySelector('#scale-label').textContent.includes('µV')")
        box = page.locator("#traces").bounding_box()
        pitch = (box["height"] - 22 - 6) / len(NAMES)  # AXIS_H and TOP in app.js

        assert "Fp1" not in session.decisions["bad_channels"]
        page.mouse.click(box["x"] + 40, box["y"] + 6 + pitch / 2)
        _wait_for(lambda: "Fp1" in session.decisions["bad_channels"])

        page.click("button[data-step=segments]")
        y = box["y"] + box["height"] / 2
        page.mouse.move(box["x"] + 300, y)
        page.mouse.down()
        page.mouse.move(box["x"] + 500, y, steps=5)
        page.mouse.up()
        _wait_for(lambda: any(s["source"] == "manual" for s in session.decisions["segments"]))

        # ICA waits for the changes queued before it, so a late channel change cannot throw the new fit away.
        page.click("button[data-step=components]")
        page.evaluate("change({ threshold_uv: 150 }); toggleChannel('Fp2'); document.querySelector('#btn-ica').click()")
        page.wait_for_selector(".comp")
        _wait_for(lambda: session.ica is not None and "Fp2" in session.decisions["bad_channels"])
        assert page.evaluate("[fmtT(16), fmtT(119.97), fmtDur(179.6)]") == ["0:16.0", "2:00.0", "3 min 0 s"]
        browser.close()
    httpd.shutdown()
    assert errors == []


def test_export_refuses_when_every_second_is_bad(server):
    _, port = server
    status, _ = _request(port, "POST", "/api/decisions", {"segments": [{"onset": 0, "duration": 60}]})
    assert status == 200
    status, body = _request(port, "POST", "/api/export", {})
    assert status == 400 and "Every second" in json.loads(body)["error"]


def test_component_choices_must_name_real_components(server):
    session, port = server
    assert _request(port, "POST", "/api/ica", {})[0] == 200
    before = json.dumps(session.decisions)
    for exclude in ([99], [-1], [1.5]):
        status, _ = _request(port, "POST", "/api/decisions", {"exclude": exclude})
        assert status == 400
        assert json.dumps(session.decisions) == before
    assert _request(port, "GET", "/api/topomap/-1")[0] == 400


def test_an_export_failure_is_a_server_error_with_its_cause(server, monkeypatch):
    session, port = server

    def fail():
        raise RuntimeError("disk full")

    monkeypatch.setattr(session, "export", fail)
    status, body = _request(port, "POST", "/api/export", {})
    assert status == 500
    assert json.loads(body)["error"] == "RuntimeError: disk full"


def test_replay_warns_when_the_saved_ica_is_missing(recording, tmp_path, capsys):
    main(["run", str(recording), "--out", str(tmp_path / "first")])
    folder = tmp_path / "first" / "sub-01" / "eeg"
    (folder / "sub-01_task-rest_desc-copilot_ica.fif").unlink()
    capsys.readouterr()
    main(["run", str(recording), "--decisions", str(folder / "sub-01_task-rest_desc-copilot_log.json")])
    assert "fits ICA again" in capsys.readouterr().err


def test_sidecar_and_summary_without_filters_or_with_one_segment(recording):
    raw = detect.load(recording)
    decisions = {
        "bad_channels": ["T7"],
        "segments": [{"onset": 1.0, "duration": 2.0}],
        "filters": {"l_freq": None, "h_freq": None, "notch": []},
        "ica": None,
    }
    assert pipeline._sidecar(raw, decisions, "rest")["SoftwareFilters"] == "n/a"
    fp = detect.fingerprint(recording, raw, None, "0" * 64)
    assert "<p>1 bad segment, 2 s" in pipeline._summary_html(decisions, fp, {}, None)
