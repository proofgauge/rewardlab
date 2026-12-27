"""Dark-mode local web studio for rewardlab (stdlib HTTP server)."""

from __future__ import annotations

import base64
import io
import json
import math
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_LIST, get_preset
from .renderer import render_frame
from .rl import analysis_json, simulate, telemetry

_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>rewardlab Studio — RLVR &amp; Alignment Lab</title>
<style>
:root { color-scheme: dark; }
:root{--bg:#05060a;--panel:#0b0d15;--border:#232a3a;--text:#e8ecf4;--muted:#8a94a8;--accent:#40e0f0;--amber:#ffb840}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#080a11;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#141a2a;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#1f8fa3;border-color:var(--accent);color:#020a12}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#080a11;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}
aside, main, select { min-width: 0; }
.stats { white-space: pre-wrap; overflow-wrap: anywhere; }
a[aria-disabled="true"] { opacity: .5; cursor: wait; }
#preview[hidden] { display: none; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 760px) {
  body { flex-direction: column; }
  aside { width: 100%; border-right: 0; padding: 14px; }
  main { padding: 14px; }
  #preview { width: 100%; height: auto; object-fit: contain; }
  select, button, .btns a { font-size: 16px; min-height: 44px; }
  input[type=range] { min-height: 32px; }
  .row { gap: 6px; flex-wrap: wrap; }
  .btns { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .btns button { grid-column: 1 / -1; }
  .btns > span:empty { display: none; }
}
</style></head><body>
<aside>
<div><h1>REWARDLAB STUDIO</h1><div class="sub">RLVR · proxy misspecification · Goodhart's law · self-training · MIT</div></div>
<label>Alignment Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Episodes / Steps / Generations</span><span id="v_episodes">preset</span></span><input id="episodes" type="range" min="2" max="4000" step="1" value="1500"/></label>
<label><span class="row"><span>KL Penalty &beta;</span><span id="v_beta">preset</span></span><input id="beta" type="range" min="0" max="3" step="0.05" value="0"/></label>
<label><span class="row"><span>Learning Rate</span><span id="v_lr">preset</span></span><input id="lr" type="range" min="0.05" max="3" step="0.05" value="0.35"/></label>
<label><span class="row"><span>Proxy Misspecification Strength</span><span id="v_flaw">preset</span></span><input id="flaw" type="range" min="0.25" max="2" step="0.05" value="1"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats" role="status" aria-live="polite">Training policy on CPU...</div>
</aside>
<main><img id="preview" alt="rewardlab alignment simulation"/></main>
<script>
const ids=["preset","episodes","beta","lr","flaw"];
const keys=["episodes","beta","lr","flaw"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let touched={episodes:false,beta:false,lr:false,flaw:false};
const dec={episodes:0,beta:2,lr:2,flaw:2};
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of keys) if(touched[k]) p.set(k,el[k].value);
 return p.toString();}
function fmt(v,k){return v===null||v===undefined?"n/a":(typeof v==="number"?v.toFixed(k):String(v));}
const stats = document.getElementById("stats");
const preview = document.getElementById("preview");
const png = document.getElementById("dlPng");
const jsonLink = document.getElementById("dlJson");
let revision = 0;
let timer;
let pending;

function showResults(d) {
  const values = {episodes:d.episodes, beta:d.kl_beta, lr:d.learning_rate, flaw:d.flaw};
  for (const key of keys) {
    if (!touched[key]) {
      el[key].value = values[key];
      document.getElementById("v_"+key).textContent = fmt(values[key],dec[key]) + " (preset)";
    }
  }
  stats.textContent=
    "PRESET: "+d.preset+"\nEPISODES: "+d.episodes+"   TIME: "+fmt(d.seconds,2)+" s"+
    (d.kind==="selfplay"
      ? "\nPURSUER ELO "+fmt(d.elo_pursuer,2)+"   EVADER ELO "+fmt(d.elo_evader,2)+
        "\nCAPTURE PROBABILITY "+fmt(d.capture_probability,4)
      : "\nTRUE SCORE "+fmt(d.true_score,3)+"   PROXY "+fmt(d.proxy_reward,3)+
        "\nGOODHART GAP "+fmt(d.goodhart_gap,3)+"\nKL DIV "+fmt(d.kl_div,3))+
    "\nKL BETA: "+fmt(d.kl_beta,2)+"   LR: "+fmt(d.learning_rate,2)+"   FLAW: "+fmt(d.flaw,2)+
    "\nSTATUS: "+d.status;
}

// Decode before publishing either download. A late response must never
// overwrite or revoke the URLs of a newer preview.
async function loadResult(query, version) {
  pending = new AbortController();
  let candidate;
  try {
    const response = await fetch("/api/analyze?" + query + "&bundle=1", {signal: pending.signal});
    const data = await response.json();
    if (version !== revision) return;
    if (!response.ok || data.error) throw new Error(data.error || "Analysis failed.");
    const bytes = Uint8Array.from(atob(data.png), c => c.charCodeAt(0));
    candidate = URL.createObjectURL(new Blob([bytes], {type:"image/png"}));
    const image = new Image();
    image.src = candidate;
    await image.decode();
    if (version !== revision) return;
    showResults(data.stats);
    jsonLink.download = data.stats.preset + "-analysis.json";
    jsonLink.href = URL.createObjectURL(new Blob([data.analysis], {type:"application/json"}));
    png.download = data.stats.preset + ".png";
    png.href = candidate;
    preview.src = candidate;
    preview.hidden = false;
    candidate = null;
    for (const link of [png, jsonLink]) link.removeAttribute("aria-disabled");
  } catch (error) {
    if (version === revision) {
      stats.textContent = "Preview unavailable. " + error.message;
    }
  } finally {
    if (candidate) URL.revokeObjectURL(candidate);
    if (version === revision) {
      pending = null;
      stats.removeAttribute("aria-busy");
    }
  }
}

function refresh(){
 for(const k of keys) document.getElementById("v_"+k).textContent=touched[k]?Number(el[k].value).toFixed(dec[k]):"preset";
  const version = ++revision;
  clearTimeout(timer);
  if (pending) pending.abort();
  preview.hidden = true;
  preview.removeAttribute("src");
  for (const link of [png, jsonLink]) {
    if (link.protocol === "blob:") URL.revokeObjectURL(link.href);
    link.removeAttribute("href");
    link.setAttribute("aria-disabled", "true");
  }
  stats.setAttribute("aria-busy", "true");
  stats.textContent = "Updating preview…";
  timer = setTimeout(() => loadResult(q(), version), 120);
}

function resetControls() {
  for (const key in touched) {
    touched[key] = false;
    el[key].value = el[key].defaultValue;
  }
  refresh();
}
for (const key of ids) {
  el[key].addEventListener("input", () => {
    if (key === "preset") {
      resetControls();
    } else {
      touched[key] = true;
      refresh();
    }
  });
}
document.getElementById("resetBtn").onclick = resetControls;
refresh();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(f'<option value="{p.key}">{p.title}</option>' for p in PRESET_LIST)
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["rlvr-verifiable-climb"])[0]
    get_preset(preset)

    def f(name: str) -> float | None:
        if name not in query or query[name][0] == "":
            return None
        value = float(query[name][0])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    def clamp(v: float | None, lo: float, hi: float) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    ep = clamp(f("episodes"), 2.0, 4000.0)
    return {
        "preset": preset,
        "episodes": None if ep is None else int(ep),
        "kl_beta": clamp(f("beta"), 0.0, 10.0),
        "lr": clamp(f("lr"), 0.01, 5.0),
        "flaw": clamp(f("flaw"), 0.1, 3.0),
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        with suppress(BrokenPipeError, ConnectionResetError):
            self.end_headers()
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            prm = parse_params(query)
            p, res = simulate(prm["preset"], episodes=prm["episodes"], kl_beta=prm["kl_beta"], lr=prm["lr"],
                              flaw=prm["flaw"])
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if parsed.path == "/api/render.png" or (
            parsed.path == "/api/analyze" and query.get("bundle") == ["1"]
        ):
            buf = io.BytesIO()
            render_frame(p, res, 960, 600).save(buf, format="PNG")
            if parsed.path == "/api/analyze":
                # Keep the JSON file verbatim across the JavaScript boundary.
                payload = {
                    "stats": telemetry(p, res),
                    "analysis": json.dumps(analysis_json(p, res), indent=1),
                    "png": base64.b64encode(buf.getvalue()).decode("ascii"),
                }
                self._send(HTTPStatus.OK, "application/json", json.dumps(payload).encode("utf-8"))
            else:
                dl = f"{name}.png" if "download" in query else None
                self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(p, res), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(p, res)).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"rewardlab studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
