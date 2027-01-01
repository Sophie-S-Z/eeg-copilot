"""A local web server for the review screen. It binds to 127.0.0.1 only."""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import mne
import numpy as np

from . import detect, pipeline

STATIC = Path(__file__).parent / "static"
MAX_POINTS = 2000
MAX_WINDOW_S = 60.0
_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}


def _finite(value) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{value!r} is not a finite number.")
    return x


class Session:
    """One recording under review, with the current decisions."""

    def __init__(self, path: str | Path, out_dir: str | Path):
        self.path, self.out_dir = Path(path), Path(out_dir)
        self.raw = detect.load(self.path)
        a = detect.analyze(self.path, self.raw)
        self.fp, self.band = a["fingerprint"], a["band"]
        self.names = detect.eeg_names(self.raw)
        self.proposals = {k: a[k] for k in ("channels", "metrics", "segments", "threshold_uv", "filters")}
        self.decisions = {
            "bad_channels": [c["name"] for c in a["channels"]],
            "segments": [dict(s) for s in a["segments"]],
            "threshold_uv": a["threshold_uv"],
            "filters": dict(a["filters"]),
            "interpolate": bool(detect.positioned(self.raw)),
            "ica": None,
        }
        self.ica = self.ica_x = self.components = None
        self.topomaps: dict[int, bytes] = {}
        self.review: dict | None = None
        self.exported: dict | None = None
        self.lock = threading.Lock()

    # State the browser needs.
    def state(self) -> dict:
        return {
            "fingerprint": self.fp,
            "proposals": self.proposals,
            "decisions": self.decisions,
            "bad_seconds": detect.bad_seconds(self.decisions["segments"]),
            "components": self.components,
            "positions": sorted(detect.positioned(self.raw) & set(self.names)),
            "review": self.review,
            "exported": self.exported,
            "out_dir": str(self.out_dir),
        }

    def _drop_ica(self) -> None:
        self.ica = self.ica_x = self.components = None
        self.decisions["ica"] = None
        self.topomaps.clear()

    def _resegment(self, threshold_uv: float | None) -> None:
        """Replace the automatic segments. Kept: segments from the file and the ones drawn by hand."""
        d = self.decisions
        segs, thr = detect.propose_segments(
            self.band,
            d["bad_channels"],
            self.ica,
            d["ica"]["exclude"] if d["ica"] else (),
            None if threshold_uv is None else threshold_uv * 1e-6,
        )
        d["threshold_uv"] = round(thr * 1e6, 1) if np.isfinite(thr) else None
        kept = [s for s in d["segments"] if s["source"] != "auto"]
        d["segments"] = sorted(kept + segs, key=lambda s: s["onset"])

    def _check_segments(self, segments: list[dict]) -> list[dict]:
        end = self.raw.n_times / self.raw.info["sfreq"]
        out = []
        for s in segments:
            onset, duration = _finite(s["onset"]), _finite(s["duration"])
            if not 0 <= onset < end or duration <= 0:
                raise ValueError(f"a segment must start between 0 and {end:g} s and last more than 0 s.")
            out.append(
                {
                    "onset": onset,
                    "duration": duration,
                    "source": s.get("source", "manual"),
                    "reason": s.get("reason", "Marked in review."),
                }
            )
        return sorted(detect.clip_segments(out, end), key=lambda s: s["onset"])

    def _check_filters(self, f: dict) -> dict:
        nyq = self.raw.info["sfreq"] / 2
        l_freq, h_freq = (None if f.get(k) in (None, "") else _finite(f[k]) for k in ("l_freq", "h_freq"))
        notch = [_finite(x) for x in f.get("notch") or []]
        for name, v in (("high-pass", l_freq), ("low-pass", h_freq)):
            if v is not None and not 0 < v < nyq:
                raise ValueError(f"the {name} must be above 0 and below {nyq:g} Hz. Leave it empty for none.")
        if l_freq and h_freq and l_freq >= h_freq:
            raise ValueError("the high-pass must be below the low-pass.")
        if any(not 0 < x < nyq for x in notch):
            raise ValueError(f"notch frequencies must be above 0 and below {nyq:g} Hz.")
        return {"l_freq": l_freq, "h_freq": h_freq, "notch": notch}

    def _check_exclude(self, exclude: list) -> list[int]:
        n = self.ica.n_components_
        if any(i != int(i) or not 0 <= i < n for i in exclude):
            raise ValueError(f"components are numbered 0 to {n - 1}.")
        return sorted({int(i) for i in exclude})

    def update(self, body: dict) -> None:
        d = self.decisions
        # Check every value first, so a bad one changes nothing.
        segments = self._check_segments(body["segments"]) if "segments" in body else None
        filters = self._check_filters(body["filters"]) if "filters" in body else None
        if "threshold_uv" in body and not _finite(body["threshold_uv"]) > 0:
            raise ValueError("the peak-to-peak limit must be above 0 µV.")
        exclude = self._check_exclude(body["exclude"]) if "exclude" in body and self.ica is not None else None
        if "bad_channels" in body:
            bads = [n for n in self.names if n in set(body["bad_channels"])]
            if bads != d["bad_channels"]:
                d["bad_channels"] = bads
                self._drop_ica()
                self._resegment(d["threshold_uv"])
        if segments is not None:
            d["segments"] = segments
        if exclude is not None:
            d["ica"]["exclude"] = exclude
            self._resegment(d["threshold_uv"])
        if "threshold_uv" in body:
            self._resegment(float(body["threshold_uv"]))
        if filters is not None:
            d["filters"] = filters
        if "interpolate" in body:
            d["interpolate"] = bool(body["interpolate"])
        self.exported = None

    def fit_ica(self) -> None:
        d = self.decisions
        ica, x = pipeline.fit_ica(self.raw, d["bad_channels"])
        comps = pipeline.describe_components(self.raw, ica, x)
        self.ica, self.ica_x, self.components = ica, x, comps
        self.topomaps.clear()
        d["ica"] = pipeline.ica_record(ica, comps)
        # A new Autoreject limit on the corrected data, since blinks no longer set it.
        self._resegment(None)
        self.proposals["threshold_uv"] = d["threshold_uv"]
        self.proposals["segments"] = [s for s in d["segments"] if s["source"] == "auto"]

    def signal(self, start: float, dur: float, view: str) -> dict:
        dur = min(max(dur, 0.5), MAX_WINDOW_S)
        start = min(max(start, 0.0), max(self.band.times[-1] - dur, 0.0))
        end = min(start + dur, self.band.times[-1])
        win = self.band.copy().crop(start, end)
        names = self.names
        if view == "sources" and self.ica is not None:
            x = self.ica.get_sources(self.ica_x.copy().crop(start, end)).get_data()
            names = [f"IC{i:02d}" for i in range(x.shape[0])]
            x = x / (np.median(np.std(x, axis=1)) or 1.0) * 20e-6  # sources have no unit
        elif view == "clean" and self.ica is not None:
            good = [n for n in names if n not in self.decisions["bad_channels"]]
            clean = win.copy().pick(good).set_eeg_reference("average", verbose="error")
            self.ica.apply(clean, exclude=self.decisions["ica"]["exclude"], verbose="error")
            x = win.get_data()
            x[[names.index(n) for n in good]] = clean.get_data()
        else:
            x = win.get_data()
        step = max(1, math.ceil(x.shape[1] / MAX_POINTS))
        data = (x[:, ::step] * 1e6).astype("<f4")
        return {
            "start": start,
            "sfreq": self.band.info["sfreq"] / step,
            "names": names,
            "n": int(data.shape[1]),
            "data": base64.b64encode(data.tobytes()).decode(),
        }

    def topomap(self, index: int) -> bytes:
        if self.ica is None:
            raise ValueError("ICA has not run.")
        if not 0 <= index < self.ica.n_components_:
            raise ValueError(f"components are numbered 0 to {self.ica.n_components_ - 1}.")
        if index not in self.topomaps:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(1.6, 1.6), dpi=120)
            mne.viz.plot_topomap(
                self.ica.get_components()[:, index],
                self.ica_x.info,
                axes=ax,
                show=False,
                contours=0,
                sensors=False,
                cmap="RdBu_r",
                outlines="head",
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            self.topomaps[index] = buf.getvalue()
        return self.topomaps[index]

    def planner_context(self) -> dict:
        d = self.decisions
        comps = [{k: c[k] for k in ("index", "label", "prob", "variance", "reasons")} for c in self.components or []]
        return {
            "fingerprint": self.fp,
            "channel_metrics": self.proposals["metrics"],
            "proposed_bad_channels": self.proposals["channels"],
            "current_bad_channels": d["bad_channels"],
            "bad_segments": {
                "count": len(d["segments"]),
                "seconds": detect.bad_seconds(d["segments"]),
                "threshold_uv": d["threshold_uv"],
            },
            "filters": d["filters"],
            "ica_components": comps,
        }

    def export(self) -> dict:
        self.exported = pipeline.export(
            self.path, self.raw, self.decisions, self.ica, self.out_dir, self.fp, self.proposals, self.components
        )
        return self.exported


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _fail(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
            self._json({"error": message}, status)

        def _local(self) -> bool:
            """Refuse requests that reach us under another host name (DNS rebinding)."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost")

        def do_GET(self):
            if not self._local():
                return self._fail("Forbidden.", HTTPStatus.FORBIDDEN)
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/state":
                    return self._json(session.state())
                if url.path == "/api/signal":
                    with session.lock:
                        return self._json(
                            session.signal(float(q.get("start", 0)), float(q.get("dur", 10)), q.get("view", "raw"))
                        )
                if url.path.startswith("/api/topomap/"):
                    with session.lock:
                        png = session.topomap(int(url.path.rsplit("/", 1)[1]))
                    return self._send(200, png, "image/png")
                if url.path == "/report" and session.exported:
                    return self._send(200, Path(session.exported["report"]).read_bytes(), "text/html")
            except (ValueError, IndexError) as e:
                return self._fail(str(e))
            except ConnectionError:  # the browser dropped the request, for example a newer scroll replaced it
                return None
            except Exception as e:  # keep the screen usable, say what failed, and keep the trace in the terminal
                traceback.print_exc()
                return self._fail(f"{type(e).__name__}: {e}", HTTPStatus.INTERNAL_SERVER_ERROR)
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            file = (STATIC / name).resolve()
            if file.parent != STATIC.resolve() or not file.is_file():
                return self._fail("Not found.", HTTPStatus.NOT_FOUND)
            self._send(200, file.read_bytes(), _TYPES.get(file.suffix, "application/octet-stream"))

        def do_POST(self):
            if not self._local():
                return self._fail("Forbidden.", HTTPStatus.FORBIDDEN)
            # A page on another site cannot send JSON with this header without a preflight we never answer.
            if self.headers.get("Content-Type") != "application/json":
                return self._fail("Expected application/json.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/review":
                    # The call to Claude can take a minute, so the signal view must not wait for it.
                    with session.lock:
                        context = session.planner_context()
                    try:
                        result = _second_opinion(context)
                    except RuntimeError as e:  # a plain message about the Claude call
                        return self._fail(str(e), HTTPStatus.BAD_GATEWAY)
                    with session.lock:
                        session.review = result
                        return self._json(session.state())
                with session.lock:
                    if self.path == "/api/decisions":
                        session.update(body)
                    elif self.path == "/api/ica":
                        session.fit_ica()
                    elif self.path == "/api/export":
                        session.export()
                    else:
                        return self._fail("Not found.", HTTPStatus.NOT_FOUND)
                    return self._json(session.state())
            except (ValueError, KeyError, TypeError) as e:
                return self._fail(f"Could not apply that change: {e}")
            except ConnectionError:  # the browser dropped the request, for example a newer scroll replaced it
                return None
            except Exception as e:  # keep the screen usable, say what failed, and keep the trace in the terminal
                traceback.print_exc()
                return self._fail(f"{type(e).__name__}: {e}", HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def _second_opinion(context: dict) -> dict:
    try:
        from . import planner
    except ImportError as e:
        raise RuntimeError("Second opinion needs the optional extra: pip install 'eeg-copilot[planner]'.") from e
    return planner.review(context)


def serve(session: Session, port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
