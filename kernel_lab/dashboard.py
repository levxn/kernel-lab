"""Live dashboard: watch training runs (and benchmark results) in your browser.

    python -m kernel_lab.dashboard                          # then open http://localhost:8000
    python -m kernel_lab.dashboard --run "--device cpu --preset tiny" --run "--device cuda"

`train.py` appends a line to results/live_<tag>.jsonl at every log step; this server reads those
files and the page redraws once per second. Overlaying several runs lets you compare CPU vs GPU,
or naive vs Triton backends, as they train.

Only the Python standard library is used (no torch needed to view), and the page draws its charts
with plain JavaScript, so it works offline. On a remote machine, forward the port:
    ssh -L 8000:localhost:8000 user@host
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

IMAGE_NAME = re.compile(r"^[A-Za-z0-9_.\-]+\.png$")  # no slashes, so no path traversal


def read_runs(results_dir):
    """All live_*.jsonl files as {tag, start, steps, end, status}."""
    runs = []
    for path in sorted(Path(results_dir).glob("live_*.jsonl")):
        start, end, steps = None, None, []
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # the line being written right now may be incomplete
            kind = rec.get("type")
            if kind == "start":
                start = rec
            elif kind == "step":
                steps.append(rec)
            elif kind == "end":
                end = rec
        age = time.time() - path.stat().st_mtime
        status = "finished" if end else ("running" if age < 30 else "stopped")
        runs.append({"tag": path.stem[len("live_"):], "start": start, "steps": steps, "end": end, "status": status})
    return runs


def read_bench(results_dir):
    out = []
    for path in sorted(Path(results_dir).glob("bench_*.json")):
        try:
            out.append(json.loads(path.read_text()))
        except ValueError:
            pass
    return out


def make_handler(results_dir, vis_dir):
    results_dir, vis_dir = Path(results_dir), Path(vis_dir)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/api/runs":
                self._json(read_runs(results_dir))
            elif path == "/api/bench":
                self._json(read_bench(results_dir))
            elif path == "/api/images":
                names = sorted(p.name for p in vis_dir.glob("*.png")) if vis_dir.is_dir() else []
                self._json(names)
            elif path.startswith("/img/"):
                name = path[len("/img/"):]
                file = vis_dir / name
                if IMAGE_NAME.match(name) and file.is_file():
                    self._send(file.read_bytes(), "image/png")
                else:
                    self._send(b"not found", "text/plain", 404)
            else:
                self._send(b"not found", "text/plain", 404)

        def log_message(self, *args):  # keep the terminal quiet
            pass

    return Handler


def make_server(host, port, results_dir="results", vis_dir="visualizations"):
    return ThreadingHTTPServer((host, port), make_handler(results_dir, vis_dir))


def start_runs(run_args, results_dir):
    """Start one training subprocess per --run string. Output goes to results/run_<i>.log."""
    procs = []
    Path(results_dir).mkdir(exist_ok=True)
    for i, arg_string in enumerate(run_args):
        args = shlex.split(arg_string)
        if "--tag" not in args:
            args += ["--tag", f"run{i + 1}"]  # keep concurrent runs from overwriting each other
        log = open(Path(results_dir) / f"run_{i + 1}.log", "w")
        cmd = [sys.executable, "-m", "kernel_lab.train", *args]
        print("starting:", " ".join(cmd))
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    return procs


def main(argv=None):
    p = argparse.ArgumentParser(description="Live dashboard for kernel_lab runs and benchmarks.")
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other machines (no password!)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--results", default="results")
    p.add_argument("--vis", default="visualizations")
    p.add_argument("--run", action="append", default=[], metavar="ARGS",
                   help='start a training run with these train.py arguments, e.g. --run "--device cpu --preset tiny"')
    args = p.parse_args(argv)

    server = make_server(args.host, args.port, args.results, args.vis)
    procs = start_runs(args.run, args.results)
    print(f"Dashboard: http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}   (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        server.server_close()


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>kernel-lab dashboard</title>
<style>
  :root { --bg:#0f1217; --panel:#171b22; --panel2:#1e232c; --line:#2a303b; --text:#e6e9ee; --muted:#8c96a5;
          --good:#5bc07a; --bad:#ef6a6c; --accent:#6aa7ff; }
  * { box-sizing:border-box; }
  body { font-family: -apple-system, "Segoe UI", system-ui, sans-serif; background:var(--bg); color:var(--text); margin:0; }
  header { padding:10px 24px; background:var(--panel); border-bottom:1px solid var(--line); display:flex; gap:24px; align-items:center; position:sticky; top:0; z-index:5; }
  header h1 { font-size:16px; margin:0; letter-spacing:.3px; }
  nav { display:flex; gap:4px; }
  nav button { background:none; border:none; color:var(--muted); font-size:14px; padding:8px 14px; cursor:pointer; border-radius:6px; }
  nav button:hover { background:var(--panel2); color:var(--text); }
  nav button.active { color:var(--text); background:var(--panel2); }
  #status { margin-left:auto; }
  main { padding:20px 24px 40px; max-width:1500px; margin:0 auto; }
  h2 { font-size:18px; margin:26px 0 4px; }
  .muted { color:var(--muted); font-size:12px; }
  .good { color:var(--good); } .bad { color:var(--bad); }
  .hidden { display:none !important; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
  .card h3 { margin:0 0 2px; font-size:14px; }
  .hint { color:var(--muted); font-size:12px; margin-bottom:8px; }

  /* comparison banner */
  #summary { margin-bottom:14px; padding:12px 16px; background:linear-gradient(90deg, #1a2433, var(--panel)); border:1px solid #2c3d57; border-radius:10px; }
  #summary .line { font-size:15px; line-height:1.7; }
  #summary .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }

  /* run cards */
  .cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(380px, 1fr)); gap:14px; margin-bottom:14px; }
  .run { background:var(--panel); border:1px solid var(--line); border-top-width:4px; border-radius:10px; padding:12px 16px 14px; }
  .run-head { display:flex; align-items:center; gap:10px; }
  .run-head label { display:flex; align-items:center; gap:8px; font-size:16px; font-weight:600; cursor:pointer; }
  .pill { margin-left:auto; font-size:12px; padding:2px 10px; border-radius:20px; background:var(--panel2); color:var(--muted); display:flex; align-items:center; gap:6px; }
  .pill i { width:8px; height:8px; border-radius:50%; background:var(--muted); display:inline-block; }
  .pill.running i { background:var(--good); animation:pulse 1.2s infinite; }
  .pill.finished i { background:var(--accent); }
  .pill.stopped i { background:var(--bad); }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.25; } }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0; }
  .chip { font-size:12px; padding:2px 8px; border-radius:6px; background:var(--panel2); color:var(--muted); }
  .chip b { color:var(--text); font-weight:600; }
  .chip.accent { background:#1d3050; color:#a9c9ff; } .chip.accent b { color:#fff; }
  .base { font-size:11px; color:var(--muted); border:1px solid var(--line); border-radius:4px; padding:0 6px; }
  .progress { height:6px; background:var(--panel2); border-radius:3px; overflow:hidden; margin:6px 0 4px; }
  .progress div { height:100%; transition:width .6s; }
  .stats { display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; margin-top:10px; }
  .stat .v { font-size:20px; font-weight:650; font-variant-numeric:tabular-nums; }
  .stat .l { font-size:11px; color:var(--muted); }

  /* charts */
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(520px, 1fr)); gap:14px; }
  canvas { width:100%; height:270px; display:block; }

  /* benchmarks */
  .brow { display:grid; grid-template-columns:230px 1fr 190px; gap:12px; align-items:center; padding:5px 0; font-size:13px; }
  .bname { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .lvl { font-size:11px; padding:0 6px; margin-right:6px; border-radius:4px; background:#1d3050; color:#a9c9ff; }
  .btrack { background:var(--panel2); border-radius:4px; height:20px; position:relative; }
  .bbar { height:100%; border-radius:4px; }
  .bbar.ref { background:#6b7686; } .bbar.ok { background:var(--accent); }
  .bval { font-variant-numeric:tabular-nums; display:flex; gap:8px; align-items:center; }
  .chipx { font-size:12px; padding:1px 8px; border-radius:20px; font-weight:600; }
  .chipx.good { background:#173524; } .chipx.bad { background:#3a1b1c; }
  .bsub { grid-column:2 / 4; font-size:11px; color:var(--muted); margin-top:-4px; }
  .benchgrid { display:grid; grid-template-columns:repeat(auto-fit, minmax(640px, 1fr)); gap:14px; margin-top:10px; }
  table { border-collapse:collapse; font-size:12px; margin:8px 0; }
  th, td { padding:4px 10px; text-align:left; border-bottom:1px solid var(--line); }
  th { color:var(--muted); font-weight:600; }
  summary { cursor:pointer; color:var(--muted); font-size:12px; margin-top:8px; }
  .imggrid { display:grid; grid-template-columns:repeat(auto-fit, minmax(560px, 1fr)); gap:14px; }
  img { max-width:100%; background:#fff; border-radius:6px; display:block; }
</style></head>
<body>
<header><h1>kernel-lab</h1>
  <nav><button id="t-live" class="active">Live runs</button><button id="t-bench">Benchmarks</button><button id="t-img">Images</button></nav>
  <span id="status" class="muted"></span></header>
<main>
  <section id="live">
    <div id="summary" class="hidden"></div>
    <div id="cards" class="cards"></div>
    <div id="charts" class="grid2"></div>
  </section>
  <section id="bench" class="hidden"></section>
  <section id="img" class="hidden"></section>
</main>
<script>
const COLORS = ["#6aa7ff", "#ffa94d", "#5bc07a", "#f0647a", "#b992e8", "#4fd1c5", "#f2d15a", "#ff9fb7"];
const LINE_METRICS = [
  { key: "loss",  title: "Training loss",              hint: "lower is better", skipFirst: false },
  { key: "tok_s", title: "Throughput (tokens / second)", hint: "higher is better. First log point hidden: it includes compilation.", skipFirst: true },
  { key: "ms",    title: "Step time (ms)",             hint: "lower is better. First log point hidden: it includes compilation.", skipFirst: true },
];
let runs = [], hidden = new Set(), hover = {}, colorMap = {}, lastCardSig = "";

function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
function fmt(v, d) { return v === null || v === undefined ? "-" : Number(v).toFixed(d); }
function fmtInt(v) { return v === null || v === undefined ? "-" : Math.round(v).toLocaleString(); }
function colorFor(tag) { if (!(tag in colorMap)) colorMap[tag] = COLORS[Object.keys(colorMap).length % COLORS.length]; return colorMap[tag]; }
function visibleRuns() { return runs.filter(r => !hidden.has(r.tag)); }
function lastStep(r) { return r.steps.length ? r.steps[r.steps.length - 1] : null; }
function fmtNum(v) { const a = Math.abs(v); if (a >= 1e6) return Number((v / 1e6).toPrecision(3)) + "M"; if (a >= 1e4) return Number((v / 1e3).toPrecision(3)) + "k"; return String(Number(v.toPrecision(4))); }
function fmtMetric(key, v) { return key === "loss" ? v.toFixed(4) : key === "tok_s" ? fmtInt(v) : v.toFixed(1); }
function niceTicks(lo, hi, n) {
  if (hi === lo) { hi = lo + 1; lo = lo - 1; }
  const raw = (hi - lo) / (n - 1), mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const ticks = []; for (let v = Math.floor(lo / step) * step; v < hi + step * 0.999; v += step) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

// ------------------------------------------------------------------ tabs
const TABS = [["t-live", "live"], ["t-bench", "bench"], ["t-img", "img"]];
for (const [id, section] of TABS) {
  document.getElementById(id).onclick = () => {
    for (const [i2, s2] of TABS) { document.getElementById(i2).classList.toggle("active", i2 === id); document.getElementById(s2).classList.toggle("hidden", s2 !== section); }
    if (section === "bench") loadBench();
    if (section === "img") loadImages();
    if (section === "live") drawAll();
  };
}

// ------------------------------------------------------------------ comparison banner
function drawSummary() {
  const box = document.getElementById("summary"), vis = visibleRuns().filter(r => lastStep(r));
  if (vis.length < 2) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  const base = vis[0], a = lastStep(base), parts = [];
  for (const r of vis.slice(1)) {
    const b = lastStep(r), line = el("div", undefined, "line");
    const dot = el("span", undefined, "dot"); dot.style.background = colorFor(r.tag); line.appendChild(dot);
    line.appendChild(el("b", r.tag)); line.appendChild(document.createTextNode(" is "));
    if (a.tok_s && b.tok_s) {
      const ratio = b.tok_s / a.tok_s;
      line.appendChild(el("b", ratio >= 1 ? ratio.toFixed(2) + "x faster" : (1 / ratio).toFixed(2) + "x slower", ratio >= 1 ? "good" : "bad"));
    } else line.appendChild(document.createTextNode("(no speed data yet)"));
    line.appendChild(document.createTextNode(" than "));
    line.appendChild(el("b", base.tag));
    if (a.mem_mib && b.mem_mib) {
      const pct = (b.mem_mib / a.mem_mib - 1) * 100;
      line.appendChild(document.createTextNode("  ·  "));
      line.appendChild(el("span", Math.abs(pct).toFixed(0) + "% " + (pct < 0 ? "less" : "more") + " memory", pct < 0 ? "good" : "bad"));
    }
    const common = Math.min(a.step, b.step), sa = base.steps.find(s => s.step === common), sb = r.steps.find(s => s.step === common);
    if (sa && sb) {
      const d = Math.abs(sa.loss - sb.loss);
      line.appendChild(document.createTextNode("  ·  loss differs by " + d.toFixed(4) + " at step " + common + " "));
      line.appendChild(el("span", d < 0.02 ? "(same training behavior)" : "(different training behavior: check correctness)", d < 0.02 ? "good" : "bad"));
    }
    parts.push(line);
  }
  const hint = el("div", "Compared with the first run, " + base.tag + ", using the latest logged step. Runs sharing one GPU slow each other down, so use the benchmark tab for clean numbers.", "muted");
  parts.push(hint);
  box.replaceChildren(...parts);
}

// ------------------------------------------------------------------ run cards
function stat(label, value) { const d = el("div", undefined, "stat"); d.appendChild(el("div", value, "v")); d.appendChild(el("div", label, "l")); return d; }
function chip(label, value) { const c = el("span", undefined, "chip" + (value !== "naive_pytorch" ? " accent" : "")); c.appendChild(document.createTextNode(label + " ")); c.appendChild(el("b", value)); return c; }

function drawCards() {
  const data = runs.map(r => { const s = r.start || {}, l = lastStep(r) || {}; return [r.tag, r.status, hidden.has(r.tag), s.device_name, s.dtype, s.preset, s.attn, s.layernorm, s.matmul, s.steps, l.step, l.loss, l.tok_s, l.ms, l.mem_mib, r.end && r.end.val_loss]; });
  const sig = JSON.stringify(data);
  if (sig === lastCardSig) return;   // nothing changed: do not rebuild (keeps checkboxes responsive)
  lastCardSig = sig;
  const box = document.getElementById("cards");
  if (!runs.length) { const p = el("div", "No runs yet. Start one with:  python -m kernel_lab.train --steps 1000   (or launch several with python -m kernel_lab.dashboard --run \"...\")", "card muted"); box.replaceChildren(p); return; }
  const cards = runs.map((r, idx) => {
    const s = r.start || {}, l = lastStep(r) || {}, c = el("div", undefined, "run");
    c.style.borderTopColor = colorFor(r.tag); if (hidden.has(r.tag)) c.style.opacity = 0.45;
    const head = el("div", undefined, "run-head"), label = el("label"), cb = el("input"); cb.type = "checkbox"; cb.checked = !hidden.has(r.tag);
    cb.onchange = () => { if (cb.checked) hidden.delete(r.tag); else hidden.add(r.tag); lastCardSig = ""; drawAll(); };
    label.appendChild(cb); label.appendChild(document.createTextNode(r.tag)); head.appendChild(label);
    if (idx === runs.findIndex(x => !hidden.has(x.tag)) && visibleRuns().length > 1) head.appendChild(el("span", "baseline", "base"));
    const pill = el("span", undefined, "pill " + r.status); pill.appendChild(el("i")); pill.appendChild(document.createTextNode(r.status)); head.appendChild(pill);
    c.appendChild(head);
    c.appendChild(el("div", [s.device_name || s.device || "", s.dtype, s.preset && ("preset " + s.preset)].filter(Boolean).join("  ·  "), "muted"));
    const chips = el("div", undefined, "chips"); chips.appendChild(chip("attention", s.attn || "-")); chips.appendChild(chip("layernorm", s.layernorm || "-")); chips.appendChild(chip("matmul", s.matmul || "-")); c.appendChild(chips);
    const frac = s.steps && l.step ? Math.min(1, l.step / s.steps) : 0, prog = el("div", undefined, "progress"), bar = el("div"); bar.style.width = (frac * 100) + "%"; bar.style.background = colorFor(r.tag); prog.appendChild(bar); c.appendChild(prog);
    c.appendChild(el("div", "step " + (l.step || 0) + " / " + (s.steps || "?"), "muted"));
    const stats = el("div", undefined, "stats");
    stats.appendChild(stat("tokens / s", fmtInt(l.tok_s))); stats.appendChild(stat("ms / step", fmt(l.ms, 1)));
    stats.appendChild(stat("peak MiB", fmtInt(l.mem_mib))); stats.appendChild(stat("train loss", fmt(l.loss, 4))); stats.appendChild(stat("val loss", r.end ? fmt(r.end.val_loss, 4) : "-"));
    c.appendChild(stats);
    return c;
  });
  box.replaceChildren(...cards);
}

// ------------------------------------------------------------------ charts
const chartsDiv = document.getElementById("charts"), canvases = {};
for (const m of [...LINE_METRICS, { key: "mem", title: "Peak GPU memory (MiB)", hint: "lower is better. Shows the latest logged value per run." }]) {
  const card = el("div", undefined, "card"); card.appendChild(el("h3", m.title)); card.appendChild(el("div", m.hint, "hint"));
  const c = el("canvas"); card.appendChild(c); chartsDiv.appendChild(card); canvases[m.key] = c;
  if (m.key !== "mem") {
    c.onmousemove = e => { hover[m.key] = e.offsetX; drawLine(m); };
    c.onmouseleave = () => { delete hover[m.key]; drawLine(m); };
  }
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); g.font = "12px -apple-system, system-ui, sans-serif";
  return { g, W, H };
}

function drawLine(m) {
  const canvas = canvases[m.key], { g, W, H } = setupCanvas(canvas);
  const series = visibleRuns().map(r => {
    const steps = m.skipFirst && r.steps.length > 1 ? r.steps.slice(1) : r.steps;
    return { tag: r.tag, color: colorFor(r.tag), pts: steps.filter(s => s[m.key] !== null && s[m.key] !== undefined).map(s => [s.step, s[m.key]]) };
  }).filter(s => s.pts.length);
  g.fillStyle = "#8c96a5";
  if (!series.length) { g.fillText("waiting for data...", 14, 24); return; }
  const all = series.flatMap(s => s.pts), L = 58, R = 16, T = 10, B = 34;
  const x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0]) , x0 + 1);
  const yt = niceTicks(Math.min(...all.map(p => p[1])), Math.max(...all.map(p => p[1])), 5), y0 = yt[0], y1 = yt[yt.length - 1];
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  g.strokeStyle = "#2a303b"; g.lineWidth = 1; g.textAlign = "right";
  for (const v of yt) { const y = Math.round(Y(v)) + 0.5; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText(fmtNum(v), L - 8, y + 4); }
  g.textAlign = "center";
  for (const v of niceTicks(x0, x1, 6).filter(v => v >= x0 && v <= x1)) g.fillText(fmtNum(v), Math.max(L, Math.min(W - R, X(v))), H - 14);
  g.fillText("step", L + (W - L - R) / 2, H - 1);
  series.forEach((s, k) => {   // earlier runs are drawn thicker so identical curves stay visible
    g.strokeStyle = s.color; g.lineWidth = Math.max(1.5, 4.5 - 1.5 * k); g.lineJoin = "round"; g.beginPath();
    s.pts.forEach((p, i) => i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))); g.stroke();
  });
  if (hover[m.key] === undefined) return;
  // hover: vertical guide, a dot per run, and a tooltip with the exact values
  const target = x0 + (hover[m.key] - L) / (W - L - R) * (x1 - x0);
  let best = all[0]; for (const p of all) if (Math.abs(p[0] - target) < Math.abs(best[0] - target)) best = p;
  const xs = X(best[0]); g.strokeStyle = "#8c96a5"; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(xs, T); g.lineTo(xs, H - B); g.stroke(); g.setLineDash([]);
  const rows = [];
  for (const s of series) { let near = s.pts[0]; for (const p of s.pts) if (Math.abs(p[0] - best[0]) < Math.abs(near[0] - best[0])) near = p;
    g.fillStyle = s.color; g.beginPath(); g.arc(X(near[0]), Y(near[1]), 4.5, 0, 6.3); g.fill(); rows.push([s.color, s.tag + ": " + fmtMetric(m.key, near[1])]); }
  const title = "step " + best[0], boxW = Math.max(g.measureText(title).width, ...rows.map(r => g.measureText(r[1]).width + 16)) + 20, boxH = 22 + rows.length * 19;
  let bx = xs + 14; if (bx + boxW > W - 4) bx = xs - boxW - 14; const by = T + 6;
  g.fillStyle = "#0f1217ee"; g.strokeStyle = "#3a4250"; g.beginPath(); g.rect(bx, by, boxW, boxH); g.fill(); g.stroke();
  g.textAlign = "left"; g.fillStyle = "#8c96a5"; g.fillText(title, bx + 10, by + 16);
  rows.forEach((r, i) => { g.fillStyle = r[0]; g.fillRect(bx + 10, by + 27 + i * 19, 8, 8); g.fillStyle = "#e6e9ee"; g.fillText(r[1], bx + 24, by + 35 + i * 19); });
}

function drawMem() {
  const { g, W, H } = setupCanvas(canvases.mem);
  const items = visibleRuns().map(r => ({ tag: r.tag, color: colorFor(r.tag), v: (lastStep(r) || {}).mem_mib })).filter(i => i.v !== null && i.v !== undefined);
  g.fillStyle = "#8c96a5";
  if (!items.length) { g.fillText("no GPU memory data (CPU runs do not report it)", 14, 24); return; }
  const max = Math.max(...items.map(i => i.v)) * 1.12, L = 120, R = 100, rowH = Math.min(52, (H - 10) / items.length);
  items.forEach((it, i) => {
    const y = 8 + i * rowH, w = (W - L - R) * it.v / max;
    g.textAlign = "right"; g.fillStyle = "#e6e9ee"; g.fillText(it.tag.length > 16 ? it.tag.slice(0, 15) + "…" : it.tag, L - 10, y + rowH / 2 + 3);
    g.fillStyle = it.color; g.fillRect(L, y + rowH * 0.18, w, rowH * 0.5);
    g.textAlign = "left"; g.fillStyle = "#e6e9ee"; g.fillText(fmtInt(it.v) + " MiB", L + w + 8, y + rowH / 2 + 3);
  });
}

function drawAll() { drawSummary(); drawCards(); for (const m of LINE_METRICS) drawLine(m); drawMem(); }

async function poll() {
  try { runs = await (await fetch("/api/runs")).json(); document.getElementById("status").textContent = "updated " + new Date().toLocaleTimeString();
    if (!document.getElementById("live").classList.contains("hidden")) drawAll();
  } catch (e) { document.getElementById("status").textContent = "disconnected"; }
}
setInterval(poll, 1000); poll();
window.onresize = () => { lastCardSig = ""; drawAll(); };

// ------------------------------------------------------------------ benchmarks tab
function backendLabel(op, b) { return op === "matmul" && b === "naive_pytorch" ? "naive_pytorch (vendor BLAS, the ceiling)" : b; }

async function loadBench() {
  const box = document.getElementById("bench"), data = await (await fetch("/api/bench")).json();
  if (!data.length) { box.replaceChildren(el("p", "No benchmark results yet. Run:  python -m kernel_lab.bench.cli bench --op all", "muted")); return; }
  const parts = [el("p", "Bars show latency: shorter is faster. The coloured chip compares each backend with naive_pytorch. Backends that failed the correctness check are listed but never timed.", "muted")];
  for (const d of data) {
    const m = d.meta || {};
    parts.push(el("h2", d.op));
    parts.push(el("div", [m.device_name, m.dtype, "torch " + m.torch, "triton " + (m.triton || "none"), m.flush_cache ? "cold cache" : "warm cache", m.timestamp].filter(Boolean).join("  |  "), "muted"));
    const grid = el("div", undefined, "benchgrid");
    for (const shape of [...new Set(d.rows.map(r => r.shape))]) {
      const rows = d.rows.filter(r => r.shape === shape), maxMs = Math.max(...rows.map(r => r.latency_ms || 0), 1e-9), card = el("div", undefined, "card");
      card.appendChild(el("h3", shape)); card.appendChild(el("div", Object.entries(rows[0].dims || {}).map(([k, v]) => k + "=" + v).join("  "), "hint"));
      for (const r of rows) {
        const row = el("div", undefined, "brow"), nm = el("div", backendLabel(d.op, r.backend), "bname");
        if (r.level !== undefined && r.level !== null) nm.prepend(el("span", "L" + r.level, "lvl"));
        row.appendChild(nm);
        const track = el("div", undefined, "btrack");
        if (r.latency_ms) { const bar = el("div", undefined, "bbar " + (r.status === "reference" ? "ref" : "ok")); bar.style.width = Math.max(1, r.latency_ms / maxMs * 100) + "%"; track.appendChild(bar); }
        else track.appendChild(el("span", " " + r.status + (r.message ? ": " + r.message : ""), "bad"));
        row.appendChild(track);
        const val = el("div", undefined, "bval");
        if (r.latency_ms) { val.appendChild(el("span", fmt(r.latency_ms, 3) + " ms"));
          if (r.status !== "reference" && r.speedup_vs_naive) { const sp = r.speedup_vs_naive; val.appendChild(el("span", sp >= 1 ? sp.toFixed(2) + "x faster" : (1 / sp).toFixed(2) + "x slower", "chipx " + (sp >= 1 ? "good" : "bad"))); } }
        row.appendChild(val); card.appendChild(row);
        if (r.latency_ms) card.appendChild(el("div", [fmt(r.tflops, 2) + " TFLOP/s", fmt(r.gbps, 0) + " GB/s", r.peak_mem_mib != null ? fmt(r.peak_mem_mib, 1) + " MiB extra" : null, "max error " + Number(r.max_abs_err).toExponential(1)].filter(Boolean).join("  ·  "), "bsub"));
      }
      grid.appendChild(card);
    }
    parts.push(grid);
    const det = el("details"); det.appendChild(el("summary", "raw table"));
    const t = el("table"), h = el("tr");
    for (const c of ["shape", "backend", "status", "latency ms", "speedup", "TFLOP/s", "GB/s", "extra mem MiB", "max abs err"]) h.appendChild(el("th", c));
    t.appendChild(h);
    for (const r of d.rows) { const tr = el("tr"); [r.shape, r.backend, r.status, fmt(r.latency_ms, 3), r.speedup_vs_naive ? fmt(r.speedup_vs_naive, 2) + "x" : "-", fmt(r.tflops, 2), fmt(r.gbps, 1), fmt(r.peak_mem_mib, 1), r.max_abs_err != null ? Number(r.max_abs_err).toExponential(2) : "-"].forEach(v => tr.appendChild(el("td", v))); t.appendChild(tr); }
    det.appendChild(t); parts.push(det);
  }
  box.replaceChildren(...parts);
}

// ------------------------------------------------------------------ images tab
async function loadImages() {
  const box = document.getElementById("img"), names = await (await fetch("/api/images")).json();
  if (!names.length) { box.replaceChildren(el("p", "No images in visualizations/ yet.", "muted")); return; }
  const grid = el("div", undefined, "imggrid");
  for (const n of names) {
    const card = el("div", undefined, "card"); card.appendChild(el("h3", n)); const url = "/img/" + encodeURIComponent(n) + "?t=" + Date.now();
    const a = el("a"); a.href = url; a.target = "_blank"; const im = el("img"); im.src = url; a.appendChild(im); card.appendChild(a); grid.appendChild(card);
  }
  box.replaceChildren(el("p", "Click an image to open it full size.", "muted"), grid);
}
</script></body></html>
"""


if __name__ == "__main__":
    main()
