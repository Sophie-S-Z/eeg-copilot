"use strict";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const LABEL_W = 70;
const AXIS_H = 22;
const TOP = 6;

let S = null; // state from the server
const ui = { step: "channels", view: "raw", start: 0, dur: 10, scale: null, sig: null, drag: null, busy: "" };

/* ---------- server ---------- */

async function api(path, body, signal) {
  const init = body === undefined ? { signal } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({ error: `The server answered ${res.status}.` }));
  if (!res.ok) throw new Error(data.error || `The server answered ${res.status}.`);
  return data;
}

async function act(path, body, busy) {
  ui.busy = busy || "";
  if (busy) render();
  try {
    S = await api(path, body);
    return true;
  } catch (e) {
    toast(e.message, true);
    return false;
  } finally {
    ui.busy = "";
    render();
    loadSignal();
  }
}
// Changes, ICA and export run one at a time. Each body is built when its turn comes, from the newest state,
// so quick clicks do not undo each other.
let queue = Promise.resolve();
const enqueue = (path, make, busy) => (queue = queue.then(() => act(path, typeof make === "function" ? make() : make, busy)));
const change = (make) => enqueue("/api/decisions", make);

let sigCtl = null;
async function loadSignal() {
  sigCtl?.abort();
  sigCtl = new AbortController();
  if (ui.view !== "raw" && !S.components) ui.view = "raw";
  const q = new URLSearchParams({ start: ui.start, dur: ui.dur, view: ui.view });
  try {
    const d = await api(`/api/signal?${q}`, undefined, sigCtl.signal);
    const bytes = Uint8Array.from(atob(d.data), (c) => c.charCodeAt(0));
    const all = new Float32Array(bytes.buffer);
    d.rows = d.names.map((_, i) => all.subarray(i * d.n, (i + 1) * d.n));
    ui.sig = d;
    ui.start = d.start;
    if (ui.scale === null) ui.scale = autoScale(d.rows);
    renderToolbar();
    draw();
  } catch (e) {
    if (e.name !== "AbortError") toast(e.message, true);
  }
}

function autoScale(rows) {
  const sds = rows.map((r) => {
    let m = 0, v = 0;
    for (const x of r) m += x;
    m /= r.length || 1;
    for (const x of r) v += (x - m) ** 2;
    return Math.sqrt(v / (r.length || 1));
  }).sort((a, b) => a - b);
  const med = sds[Math.floor(sds.length / 2)] || 10;
  return niceScale(med * 4);
}
const SCALES = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 2000];
const niceScale = (v) => SCALES.find((s) => s >= v) || SCALES[SCALES.length - 1];

/* ---------- canvas ---------- */

function fit(cv) {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w: r.width, h: r.height, ctx };
}

let hatch = null;
function hatchPattern(ctx) {
  if (hatch) return hatch;
  const c = document.createElement("canvas");
  c.width = c.height = 8;
  const g = c.getContext("2d");
  g.fillStyle = css("--reject-soft");
  g.fillRect(0, 0, 8, 8);
  g.strokeStyle = "rgba(194, 65, 12, 0.45)";
  g.lineWidth = 1.5;
  g.beginPath();
  g.moveTo(-2, 10); g.lineTo(10, -2);
  g.moveTo(6, 10); g.lineTo(10, 6);
  g.moveTo(-2, 2); g.lineTo(2, -2);
  g.stroke();
  hatch = ctx.createPattern(c, "repeat");
  return hatch;
}

function geometry() {
  const cv = $("#traces");
  const r = cv.getBoundingClientRect();
  const plotW = r.width - LABEL_W - 10;
  const plotH = r.height - AXIS_H - TOP;
  const n = ui.sig ? ui.sig.names.length : 1;
  return { r, plotW, plotH, pitch: plotH / n, tx: (t) => LABEL_W + ((t - ui.start) / ui.dur) * plotW, xt: (x) => ui.start + ((x - LABEL_W) / plotW) * ui.dur };
}

function rowFlags() {
  const d = ui.sig;
  if (ui.view === "sources") {
    const ex = new Set(S.decisions.ica?.exclude || []);
    return d.names.map((_, i) => ex.has(i));
  }
  const bad = new Set(S.decisions.bad_channels);
  return d.names.map((n) => bad.has(n));
}

function draw() {
  const { w, h, ctx } = fit($("#traces"));
  ctx.clearRect(0, 0, w, h);
  const d = ui.sig;
  if (!d || !S) return;
  const { plotW, plotH, pitch, tx } = geometry();
  const end = ui.start + ui.dur;

  // Bad segments, hatched like a marked chart.
  ctx.fillStyle = hatchPattern(ctx);
  for (const s of S.decisions.segments) {
    const a = Math.max(tx(s.onset), LABEL_W), b = Math.min(tx(s.onset + s.duration), LABEL_W + plotW);
    if (b > a) ctx.fillRect(a, TOP, b - a, plotH);
  }
  if (ui.drag) {
    const a = tx(Math.min(ui.drag.t0, ui.drag.t1)), b = tx(Math.max(ui.drag.t0, ui.drag.t1));
    ctx.fillStyle = "rgba(47, 91, 211, 0.12)";
    ctx.fillRect(a, TOP, b - a, plotH);
  }

  // Second grid and time axis.
  ctx.font = `11px ${css("--font")}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const tick = ui.dur <= 10 ? 1 : 5;
  for (let t = Math.ceil(ui.start / tick) * tick; t <= end + 1e-9; t += tick) {
    const x = Math.round(tx(t)) + 0.5;
    ctx.strokeStyle = css("--rule");
    ctx.beginPath(); ctx.moveTo(x, TOP); ctx.lineTo(x, TOP + plotH); ctx.stroke();
    ctx.fillStyle = css("--ink-3");
    if (x < LABEL_W + plotW - 12) ctx.fillText(`${t.toFixed(0)} s`, x, TOP + plotH + 5);
  }

  // Traces.
  const flags = rowFlags();
  const gain = pitch / ui.scale;
  const every = Math.max(1, Math.ceil(10 / pitch));
  const fontPx = Math.min(11, Math.max(9, pitch - 2));
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.font = `${fontPx}px ${css("--font")}`;
  ctx.lineJoin = "round";
  const trace = css("--trace"), reject = css("--reject");
  ctx.save();
  ctx.beginPath();
  ctx.rect(LABEL_W, TOP, plotW, plotH);
  ctx.clip();
  d.rows.forEach((row, i) => {
    const y0 = TOP + pitch * (i + 0.5);
    const flagged = flags[i];
    let mean = 0;
    for (const v of row) mean += v;
    mean /= row.length || 1;
    ctx.strokeStyle = flagged ? "rgba(194, 65, 12, 0.6)" : trace;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let j = 0; j < row.length; j++) {
      const x = tx(d.start + j / d.sfreq);
      const y = y0 - (row[j] - mean) * gain;
      j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  });
  ctx.restore();
  d.names.forEach((name, i) => {
    const y0 = TOP + pitch * (i + 0.5);
    const flagged = flags[i];
    if (flagged || i % every === 0) {
      ctx.fillStyle = flagged ? reject : css("--ink-2");
      ctx.fillText(name, LABEL_W - 8, y0);
      if (flagged) {
        const tw = ctx.measureText(name).width;
        ctx.fillRect(LABEL_W - 8 - tw, Math.round(y0), tw, 1);
      }
    }
  });
  drawOverview();
}

function drawOverview() {
  const { w, h, ctx } = fit($("#overview"));
  ctx.clearRect(0, 0, w, h);
  const total = S.fingerprint.duration_s;
  const pad = 12, bw = w - pad * 2, x = (t) => pad + (t / total) * bw;
  ctx.fillStyle = css("--paper");
  ctx.fillRect(pad, 14, bw, 12);
  ctx.fillStyle = css("--reject");
  for (const s of S.decisions.segments) ctx.fillRect(x(s.onset), 14, Math.max(1, (s.duration / total) * bw), 12);
  ctx.strokeStyle = css("--ink");
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x(ui.start), 9, Math.max(3, (ui.dur / total) * bw), 22);
}

/* ---------- interaction on the traces ---------- */

function hitRow(y) {
  const { pitch } = geometry();
  const i = Math.floor((y - TOP) / pitch);
  return ui.sig && i >= 0 && i < ui.sig.names.length ? i : -1;
}

function toggleRow(i) {
  if (ui.view === "sources") return toggleComponent(i);
  toggleChannel(ui.sig.names[i]);
}

function toggleChannel(name) {
  change(() => {
    const bad = new Set(S.decisions.bad_channels);
    bad.has(name) ? bad.delete(name) : bad.add(name);
    return { bad_channels: [...bad] };
  });
}

function toggleComponent(i) {
  change(() => {
    const ex = new Set(S.decisions.ica?.exclude || []);
    ex.has(i) ? ex.delete(i) : ex.add(i);
    return { exclude: [...ex] };
  });
}

const sameSeg = (a, b) => a.onset === b.onset && a.duration === b.duration;
const removeSegment = (seg) => change(() => ({ segments: S.decisions.segments.filter((s) => !sameSeg(s, seg)) }));

function setupTraces() {
  const cv = $("#traces");
  const local = (e) => { const r = cv.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  cv.addEventListener("mousedown", (e) => {
    if (!ui.sig) return;
    const p = local(e);
    if (p.x < LABEL_W) {
      const i = hitRow(p.y);
      if (i >= 0) toggleRow(i);
      return;
    }
    if (ui.step !== "segments") return;
    const t = geometry().xt(p.x);
    ui.drag = { t0: t, t1: t, x0: p.x };
  });
  window.addEventListener("mousemove", (e) => {
    if (!ui.sig) return;
    const p = local(e);
    const g = geometry();
    const inside = p.x >= LABEL_W && p.x <= LABEL_W + g.plotW && p.y >= 0 && p.y <= g.r.height;
    if (ui.drag) {
      ui.drag.t1 = Math.min(Math.max(g.xt(p.x), ui.start), ui.start + ui.dur);
      draw();
    }
    const i = hitRow(p.y);
    $("#cursor-label").textContent = inside && i >= 0 ? `${g.xt(p.x).toFixed(2)} s, ${ui.sig.names[i]}` : "";
  });
  window.addEventListener("mouseup", (e) => {
    if (!ui.drag) return;
    const { t0, t1, x0 } = ui.drag;
    ui.drag = null;
    if (Math.abs(local(e).x - x0) > 4) {
      const onset = Math.max(0, Math.min(t0, t1));
      const duration = Math.min(Math.max(t0, t1), S.fingerprint.duration_s) - onset;
      const seg = { onset, duration, source: "manual", reason: "Marked in review." };
      change(() => ({ segments: [...S.decisions.segments, seg] }));
    } else {
      const hit = S.decisions.segments.find((s) => t0 >= s.onset && t0 <= s.onset + s.duration);
      if (hit) removeSegment(hit);
      else draw();
    }
  });
  cv.addEventListener("wheel", (e) => {
    e.preventDefault();
    const d = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
    moveTo(ui.start + Math.sign(d) * ui.dur * 0.1);
  }, { passive: false });

  $("#overview").addEventListener("click", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const t = ((e.clientX - r.left - 12) / (r.width - 24)) * S.fingerprint.duration_s;
    moveTo(t - ui.dur / 2);
  });
}

let moveTimer = null;
function moveTo(t) {
  const max = Math.max(0, S.fingerprint.duration_s - ui.dur);
  ui.start = Math.min(Math.max(0, t), max);
  draw();
  clearTimeout(moveTimer);
  moveTimer = setTimeout(loadSignal, 60);
}

function setScale(dir) {
  const i = SCALES.indexOf(ui.scale);
  ui.scale = SCALES[Math.min(Math.max(i + dir, 0), SCALES.length - 1)];
  renderToolbar();
  draw();
}

function setupKeys() {
  document.addEventListener("keydown", (e) => {
    if (!S || e.target.closest("input, textarea, dialog") || e.metaKey || e.ctrlKey || e.altKey) return;
    const step = e.shiftKey ? ui.dur / 4 : ui.dur;
    if (e.key === "ArrowRight") moveTo(ui.start + step);
    else if (e.key === "ArrowLeft") moveTo(ui.start - step);
    else if (e.key === "+" || e.key === "=") setScale(-1);
    else if (e.key === "-" || e.key === "_") setScale(1);
    else if (e.key.toLowerCase() === "c" && S.components) setView(ui.view === "clean" ? "raw" : "clean");
    else return;
    e.preventDefault();
  });
}

function setView(v) {
  ui.view = v;
  renderToolbar();
  loadSignal();
}

/* ---------- panel ---------- */

const fmtT = (t) => {
  const tenths = Math.round(t * 10), m = Math.floor(tenths / 600);
  return `${m}:${((tenths - m * 600) / 10).toFixed(1).padStart(4, "0")}`;
};
const fmtDur = (t) => {
  const s = Math.round(t);
  return s < 120 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
};
const plural = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;
const pct = (x) => `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`;

function notesFor(step) {
  const notes = (S.review?.notes || []).filter((n) => n.step === step || (step === "export" && n.step === "filters"));
  if (!notes.length) return "";
  return `<div><h3>Second opinion</h3>${notes.map((n) => `<p class="note"><b>${esc(n.target)}</b> ${esc(n.advice)}</p>`).join("")}</div>`;
}

function panelChannels() {
  const d = S.decisions, p = S.proposals;
  const bad = new Set(d.bad_channels);
  const proposed = new Map(p.channels.map((c) => [c.name, c.reasons]));
  const listed = [...proposed.keys(), ...d.bad_channels.filter((n) => !proposed.has(n))];
  const items = listed.map((n) => `
    <li class="${bad.has(n) ? "" : "off"}">
      <span class="what">${esc(n)}</span>
      <span class="why">${esc((proposed.get(n) || ["Marked in review."]).join(" "))}</span>
      <button class="toggle act" data-ch="${esc(n)}" aria-pressed="${bad.has(n)}">${bad.has(n) ? "Bad" : "Kept"}</button>
    </li>`).join("");
  const chips = S.fingerprint.eeg_channels.map((n) =>
    `<button class="chip ${proposed.has(n) ? "proposed" : ""}" data-ch="${esc(n)}" aria-pressed="${bad.has(n)}" title="${esc(metricText(n))}">${esc(n)}</button>`).join("");
  return `
    <div>
      <h2>Channels</h2>
      <p class="lede">${p.channels.length ? `${p.channels.length} of ${S.fingerprint.eeg_channels.length} channels look bad.` : "No channel looks bad."}
      Click a name here or beside a trace to change it. Bad channels are left out of ICA, then interpolated.</p>
    </div>
    ${S.review ? `<p class="note">${esc(S.review.summary)}</p>` : ""}
    ${notesFor("channels")}
    ${listed.length ? `<ul class="items">${items}</ul>` : ""}
    <div><h3>All EEG channels</h3><div class="chips">${chips}</div></div>
    <button class="primary wide" data-goto="components">Continue to components</button>`;
}

function metricText(n) {
  const m = S.proposals.metrics[n] || {};
  const parts = [`SD ${m.std_uv} µV`];
  if (m.amp_z !== undefined) parts.push(`amplitude z ${m.amp_z}`);
  if (m.hf_z !== undefined) parts.push(`noise z ${m.hf_z}`);
  if (m.low_corr_fraction !== undefined) parts.push(`weak link ${pct(m.low_corr_fraction)}`);
  return parts.join(", ");
}

function panelSegments() {
  const d = S.decisions, segs = d.segments;
  const total = S.fingerprint.duration_s, secs = S.bad_seconds;
  const thr = d.threshold_uv ?? 1000;
  const max = Math.max(1000, Math.ceil((thr * 3) / 50) * 50);
  const shown = segs.slice(0, 200);
  const items = shown.map((s, i) => `
    <li>
      <button class="what linkish" data-jump="${s.onset}">${fmtT(s.onset)} to ${fmtT(s.onset + s.duration)}</button>
      <span class="why">${esc(s.reason)}</span>
      <button class="toggle act" data-seg="${i}" aria-pressed="true">Remove</button>
    </li>`).join("");
  return `
    <div>
      <h2>Segments</h2>
      <p class="lede">${plural(segs.length, "segment")}, ${secs.toFixed(0)} s or ${pct(secs / total)} of the recording, are marked BAD in the output.
      ${d.ica ? "The search ran on the data after ICA, so corrected blinks do not count." : ""}</p>
    </div>
    ${d.ica ? "" : `<p class="notice">ICA has not run. Blinks will show up here as segments. Run ICA in step 2 to correct them instead of cutting them.</p>`}
    ${notesFor("segments")}
    <div class="field">
      <label for="thr">Peak-to-peak limit</label>
      <div class="row"><input id="thr" type="range" min="10" max="${max}" step="1" value="${thr}"><output id="thr-out">${thr.toFixed(0)} µV</output></div>
      <small>${S.proposals.threshold_uv ? `Autoreject proposed ${S.proposals.threshold_uv.toFixed(0)} µV.` : "The recording is too short for Autoreject."} Changing the limit replaces the automatic segments and keeps the ones you drew.</small>
    </div>
    <p class="notice">Drag across the traces to add a segment. Click a hatched segment to remove it.</p>
    ${segs.length ? `<ul class="items">${items}</ul>` : `<p class="empty">No segments. Lower the limit or drag across the traces.</p>`}
    ${segs.length > shown.length ? `<p class="empty">Showing the first ${shown.length} of ${segs.length}.</p>` : ""}
    <button class="primary wide" data-goto="export">Continue to export</button>`;
}

function panelComponents() {
  const fp = S.fingerprint;
  const labelled = fp.positions.matched === fp.positions.eeg;
  if (!S.components) {
    const good = fp.eeg_channels.length - S.decisions.bad_channels.length;
    return `
      <div>
        <h2>Components</h2>
        <p class="lede">ICA splits the ${good} good channels into components. Eye blinks, heartbeat and muscle each tend to land in their own component, so you can remove them without cutting data.</p>
      </div>
      ${labelled ? "" : `<p class="notice">${fp.positions.eeg - fp.positions.matched} channels have no known scalp position, so ICLabel cannot label components. You can still choose them by eye.</p>`}
      <button class="primary wide" id="btn-ica" ${ui.busy ? "disabled" : ""}>${ui.busy === "ica" ? "Running ICA…" : "Run ICA"}</button>
      <p class="empty">ICA leaves out the bad channels from step 1 and any window over 500 µV. If you change the channels later, run ICA again.</p>
      <button class="quiet wide" data-goto="segments">Skip ICA</button>`;
  }
  const ex = new Set(S.decisions.ica.exclude);
  const cards = S.components.map((c) => {
    const lab = c.label ? `${c.label} ${Math.round(c.prob * 100)}%` : "No label";
    const path = c.psd.map((v, i) => `${i ? "L" : "M"}${(i / (c.psd.length - 1)) * 100},${18 - v * 16}`).join(" ");
    return `
      <button class="comp" data-comp="${c.index}" aria-pressed="${ex.has(c.index)}" title="${esc(c.reasons.join(" ") || "Not proposed.")}">
        <img src="/api/topomap/${c.index}?v=${S.decisions.ica.n_components}" alt="Scalp map of component ${c.index}" loading="lazy">
        <span class="id">IC${String(c.index).padStart(2, "0")} <span class="readout">${pct(c.variance)}</span></span>
        <span class="lab">${esc(lab)}</span>
        <svg viewBox="0 0 100 20" preserveAspectRatio="none" aria-hidden="true"><path d="${path}"/></svg>
      </button>`;
  }).join("");
  return `
    <div>
      <h2>Components</h2>
      <p class="lede">${ex.size} of ${S.components.length} components will be removed. Proposed: ICLabel artifact classes at 80% or more${S.components.some((c) => c.reasons.some((r) => r.includes("EOG"))) ? ", and components that follow the EOG channel" : ""}. Click a card to change it.</p>
    </div>
    ${notesFor("components")}
    <p class="notice">Press C to switch between before and after. The Components view shows each component over time.</p>
    <div class="comps">${cards}</div>
    <button class="primary wide" data-goto="segments">Continue to segments</button>`;
}

function panelExport() {
  const d = S.decisions, f = d.filters;
  const canInterp = S.positions.length > 0 && d.bad_channels.every((n) => S.positions.includes(n));
  const files = S.exported ? Object.values(S.exported).map((v) => `<li><code>${esc(v.split(/[\\/]/).pop())}</code></li>`).join("") : "";
  return `
    <div>
      <h2>Export</h2>
      <p class="lede">Writes cleaned BrainVision data in BIDS derivative naming, a channel status table, a report, and a log that can replay this review.</p>
    </div>
    ${notesFor("export")}
    <div class="grid2">
      <div class="field"><label for="f-l">High-pass, Hz</label><input id="f-l" type="number" min="0" step="0.05" value="${f.l_freq ?? ""}" placeholder="None"></div>
      <div class="field"><label for="f-h">Low-pass, Hz</label><input id="f-h" type="number" min="0" step="1" value="${f.h_freq ?? ""}" placeholder="None"></div>
    </div>
    <div class="field">
      <label for="f-n">Notch, Hz</label>
      <input id="f-n" type="text" value="${f.notch.join(", ")}" placeholder="None">
      <small>${S.fingerprint.line_noise ? `Line noise found at ${S.fingerprint.line_noise.freq} Hz, ${S.fingerprint.line_noise.db} dB above its neighbours.` : "No line noise peak found."}</small>
    </div>
    <label class="check"><input id="f-i" type="checkbox" ${d.interpolate && canInterp ? "checked" : ""} ${canInterp ? "" : "disabled"}>
      <span>Interpolate bad channels${canInterp ? "" : ". Not possible: some bad channels have no scalp position."}</span></label>
    <ul class="items">
      <li><span class="what">${plural(d.bad_channels.length, "bad channel")}</span><span class="why">${esc(d.bad_channels.join(", ") || "None")}</span></li>
      <li><span class="what">${plural(d.segments.length, "bad segment")}</span><span class="why">${S.bad_seconds.toFixed(0)} s marked BAD</span></li>
      <li><span class="what">${d.ica ? `${plural(d.ica.exclude.length, "component")} removed` : "ICA not run"}</span><span class="why">${d.ica ? esc(d.ica.exclude.map((i) => `IC${String(i).padStart(2, "0")}`).join(", ") || "None") : "The export skips ICA."}</span></li>
    </ul>
    <div class="field"><label>Output folder</label><code class="readout">${esc(S.out_dir)}</code></div>
    <button class="primary wide" id="btn-export" ${ui.busy ? "disabled" : ""}>${ui.busy === "export" ? "Exporting…" : S.exported ? "Export again" : "Export cleaned data"}</button>
    ${S.exported ? `<div><h3>Exported to the output folder</h3><ul class="files">${files}</ul></div><a class="quiet wide" href="/report" target="_blank" rel="noopener">Open report</a>` : ""}`;
}

const PANELS = { channels: panelChannels, segments: panelSegments, components: panelComponents, export: panelExport };

function renderToolbar() {
  document.querySelectorAll("[data-view]").forEach((b) => {
    b.setAttribute("aria-checked", b.dataset.view === ui.view);
    b.disabled = b.dataset.view !== "raw" && !S?.components;
  });
  document.querySelectorAll("[data-dur]").forEach((b) => b.setAttribute("aria-checked", Number(b.dataset.dur) === ui.dur));
  $("#scale-label").textContent = !ui.scale ? "" : ui.view === "sources" ? "Components, scaled to fit" : `${ui.scale} µV per row`;
  $("#hint").textContent = ui.step === "segments" ? "Drag to add a segment" : ui.view === "sources" ? "Click a name to remove it" : "Click a name to mark it bad";
}

function render() {
  if (!S) return;
  const fp = S.fingerprint, d = S.decisions;
  $("#file-name").textContent = fp.file;
  $("#file-meta").innerHTML = [
    fmtDur(fp.duration_s), `${fp.sfreq} Hz`, `${fp.eeg_channels.length} EEG channels`,
    ...Object.entries(fp.channel_types).filter(([k]) => k !== "eeg").map(([k, v]) => `${v} ${k.toUpperCase()}`),
  ].map((s) => `<span>${esc(s)}</span>`).join("");
  document.title = `${fp.file} | eeg-copilot`;
  document.querySelectorAll("[data-step]").forEach((b) => {
    if (b.dataset.step === ui.step) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
  });
  $("#count-channels").textContent = d.bad_channels.length ? `${d.bad_channels.length} bad` : "";
  $("#count-segments").textContent = d.segments.length ? pct(S.bad_seconds / fp.duration_s) : "";
  $("#count-components").textContent = d.ica ? `${d.ica.exclude.length} out` : "";
  $("#count-export").textContent = S.exported ? "Done" : "";
  $("#btn-review").disabled = !!ui.busy;
  $("#btn-review").textContent = ui.busy === "review" ? "Asking Claude…" : "Second opinion";
  $("#panel").innerHTML = PANELS[ui.step]();
  renderToolbar();
  draw();
}

function setupPanel() {
  const panel = $("#panel");
  panel.addEventListener("click", (e) => {
    const t = e.target.closest("button, a");
    if (!t) return;
    if (t.dataset.ch) {
      toggleChannel(t.dataset.ch);
    } else if (t.dataset.seg) {
      removeSegment(S.decisions.segments[Number(t.dataset.seg)]);
    } else if (t.dataset.jump) {
      moveTo(Number(t.dataset.jump) - 1);
    } else if (t.dataset.comp) {
      toggleComponent(Number(t.dataset.comp));
    } else if (t.dataset.goto) {
      goStep(t.dataset.goto);
    } else if (t.id === "btn-ica") {
      enqueue("/api/ica", {}, "ica");
    } else if (t.id === "btn-export") {
      enqueue("/api/export", {}, "export").then((ok) => ok && toast("Exported."));
    }
  });
  panel.addEventListener("input", (e) => {
    if (e.target.id === "thr") $("#thr-out").textContent = `${e.target.value} µV`;
  });
  panel.addEventListener("change", (e) => {
    const id = e.target.id;
    if (id === "thr") change({ threshold_uv: Number(e.target.value) });
    if (id === "f-l" || id === "f-h" || id === "f-n") {
      const notch = $("#f-n").value.split(/[\s,]+/).filter(Boolean).map(Number);
      if (notch.some((x) => !(x > 0))) return toast("Notch takes numbers in Hz, separated by commas.", true);
      change({ filters: { l_freq: $("#f-l").value || null, h_freq: $("#f-h").value || null, notch } });
    }
    if (id === "f-i") change({ interpolate: e.target.checked });
  });
}

function goStep(step) {
  ui.step = step;
  render();
  $("#panel").scrollTop = 0;
}

/* ---------- top bar, dialogs, toast ---------- */

let toastTimer = null;
function toast(msg, error = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.toggle("error", error);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), error ? 7000 : 2500);
}

function setupBar() {
  document.querySelectorAll("[data-step]").forEach((b) => b.addEventListener("click", () => goStep(b.dataset.step)));
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  document.querySelectorAll("[data-dur]").forEach((b) => b.addEventListener("click", () => {
    ui.dur = Number(b.dataset.dur);
    renderToolbar();
    moveTo(ui.start);
  }));
  $("#btn-fingerprint").addEventListener("click", () => {
    $("#fingerprint-text").textContent = JSON.stringify(S.fingerprint, null, 2);
    $("#dlg-fingerprint").showModal();
  });
  $("#btn-copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("#fingerprint-text").textContent);
      toast("Fingerprint copied.");
    } catch {
      toast("The browser did not allow copying. Select the text and copy it instead.", true);
    }
  });
  $("#btn-review").addEventListener("click", () => act("/api/review", {}, "review").then((ok) => ok && toast("Second opinion added to each step.")));
  window.addEventListener("resize", () => draw());
}

async function main() {
  setupBar();
  setupPanel();
  setupTraces();
  setupKeys();
  try {
    S = await api("/api/state");
  } catch {
    $("#file-name").textContent = "Could not reach eeg-copilot";
    $("#file-meta").textContent = "Start it again with: eeg-copilot review FILE";
    return;
  }
  render();
  loadSignal();
}

main();
