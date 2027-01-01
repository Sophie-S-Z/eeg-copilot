"""Command line: `eeg-copilot review FILE` and `eeg-copilot run FILE`."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import mne


def _out_dir(path: Path, out: str | None) -> Path:
    """--out, or derivatives/eeg-copilot in the BIDS dataset that holds the file, or beside the file."""
    if out:
        return Path(out)
    root = next((p for p in path.resolve().parents if (p / "dataset_description.json").exists()), path.parent)
    return root / "derivatives" / "eeg-copilot"


def review(args) -> None:
    from .server import Session, serve

    path = Path(args.file)
    print(f"Reading {path.name} and preparing proposals…")
    session = Session(path, _out_dir(path, args.out))
    httpd = serve(session, args.port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Review open at {url}\nPress Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


def run(args) -> None:
    """Clean without the review screen: accept the proposals, or replay a saved log."""
    from . import detect, pipeline

    path = Path(args.file)
    raw = detect.load(path)
    a = detect.analyze(path, raw)
    comps = None
    if args.decisions:
        log_path = Path(args.decisions)
        log = json.loads(log_path.read_text())
        if log["input"]["sha256"] != a["fingerprint"]["sha256"]:
            sys.exit(f"{path.name} is not the file this log was made from (SHA-256 differs).")
        decisions = log["decisions"]
        a = a | log["proposals"]  # keep the original proposals in the new log
        ica = None
        if decisions["ica"]:
            saved = log_path.with_name(log_path.name.replace("_log.json", "_ica.fif"))
            if saved.exists():
                ica = mne.preprocessing.read_ica(saved, verbose="error")
            else:
                print(f"{saved.name} is missing, so the replay fits ICA again with the logged seed.", file=sys.stderr)
                ica, _ = pipeline.fit_ica(raw, decisions["bad_channels"], seed=decisions["ica"]["random_state"])
    else:
        bads = [c["name"] for c in a["channels"]]
        ica = None
        if not args.no_ica:
            try:
                ica, x = pipeline.fit_ica(raw, bads)
                comps = pipeline.describe_components(raw, ica, x)
            except ValueError as e:
                ica = None
                print(f"Skipped ICA. {e}")
        record = pipeline.ica_record(ica, comps) if ica is not None else None
        segs, thr = detect.propose_segments(a["band"], bads, ica, record["exclude"] if record else ())
        decisions = {
            "bad_channels": bads,
            "segments": detect.file_segments(raw) + segs,
            "threshold_uv": round(thr * 1e6, 1) if thr != float("inf") else None,
            "filters": a["filters"],
            "interpolate": bool(detect.positioned(raw)),
            "ica": record,
        }
        a["segments"], a["threshold_uv"] = segs, decisions["threshold_uv"]
    out = Path(args.out) if args.out else (log_path.parent / "replay" if args.decisions else _out_dir(path, None))
    files = pipeline.export(path, raw, decisions, ica, out, a["fingerprint"], a, comps)
    removed = len(decisions["ica"]["exclude"]) if decisions["ica"] else 0
    print(
        f"{path.name}: {pipeline.plural(len(decisions['bad_channels']), 'bad channel')}, "
        f"{pipeline.plural(len(decisions['segments']), 'bad segment')}, "
        f"{pipeline.plural(removed, 'component')} removed."
    )
    for kind, f in files.items():
        print(f"  {kind:<9}{f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eeg-copilot", description="Review and clean EEG recordings.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("review", help="open the review screen in your browser")
    p.add_argument("file", help="EEG file (EDF, BDF, BrainVision, EEGLAB, FIF and more)")
    p.add_argument(
        "--out", help="output folder (default: derivatives/eeg-copilot in the BIDS dataset or beside the file)"
    )
    p.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: any free port)")
    p.add_argument("--no-browser", action="store_true", help="print the address and do not open a browser")
    p.set_defaults(func=review)

    p = sub.add_parser("run", help="clean without review: accept proposals or replay a log")
    p.add_argument("file", help="EEG file")
    p.add_argument("--decisions", help="a *_desc-copilot_log.json from an earlier review to replay")
    p.add_argument("--out", help="output folder (default: as for review, or replay/ beside the log)")
    p.add_argument("--no-ica", action="store_true", help="skip ICA when accepting proposals")
    p.set_defaults(func=run)

    args = parser.parse_args(argv)
    mne.set_log_level("ERROR")
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"eeg-copilot: {e}")


if __name__ == "__main__":
    main()
