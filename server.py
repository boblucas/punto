#!/usr/bin/env python3
"""Punto Grandmaster AI Web Server.

Serves the browser UI (`web/index.html`) and a `POST /ai` endpoint backed by
the CPU-only QAT-INT8 Grandmaster engine (`ai/punto_ai`, Rao-Blackwellized
Stratified CRN + exact Star2 endgame solver).

Usage:
    python3 server.py [--port 8000] [--threads 8] [--time 3000] [--no-dyn] [--record games.jsonl]
"""
import argparse
import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "web")
DEFAULT_BIN = os.path.join(ROOT, "ai", "punto_ai")
DEFAULT_MODEL = os.path.join(ROOT, "models", "full_E_qat_int8.ts")

COLOR_ID = {"red": 1, "orange": 2, "blue": 3, "green": 4}
GRID = 13
CENTER_RC = 6  # browser origin (0,0) -> engine center (6,6) = cell 84


class EngineHost:
    def __init__(self, binary, model, spec, threads, record_path=None):
        self.binary = binary
        self.model = model
        self.spec = spec
        self.threads = threads
        self.record_path = record_path
        self._proc = None
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()

    def ensure_running(self):
        if self._proc is None or self._proc.poll() is not None:
            if not os.path.exists(self.binary):
                raise RuntimeError(f"AI binary not found: {self.binary} (run ./ai/build.sh first)")
            if not os.path.exists(self.model):
                raise RuntimeError(f"Model not found: {self.model}")
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES="", OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
            cmd = [self.binary, "serve", self.model, self.spec, "--threads", str(self.threads)]
            self._proc = subprocess.Popen(
                cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                bufsize=1, text=True, env=env,
            )
        return self._proc

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()

    def _record(self, obj):
        if not self.record_path:
            return
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        with self._log_lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.record_path)), exist_ok=True)
            with open(self.record_path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())

    def choose_move(self, req):
        board = req.get("board", [])
        pending = req["pending"]
        player = int(req["current"]) - 1

        if not board:
            res = {"r": 0, "c": 0}
            self._record({"ts": time.time(), "type": "ai_move", "req": req, "move": res, "elapsed_s": 0.0})
            return res

        def to_cell(r, c):
            return (r + CENTER_RC) * GRID + (c + CENTER_RC)

        cells = [(to_cell(b["r"], b["c"]), COLOR_ID[b["color"]], int(b["value"])) for b in board]
        cnt = {c: [0] * 10 for c in (1, 2, 3, 4)}
        for arr in (req["decks"].get("1", []), req["decks"].get("2", [])):
            for card in arr:
                cnt[COLOR_ID[card["color"]]][int(card["value"])] += 1

        pc, pv = COLOR_ID[pending["color"]], int(pending["value"])
        parts = [str(player), str(pc), str(pv), str(len(cells))]
        for cell, col, val in cells:
            parts += [str(cell), str(col), str(val)]
        for c in (1, 2, 3, 4):
            for v in range(1, 10):
                parts.append(str(cnt[c][v]))
        line = " ".join(parts) + "\n"

        t0 = time.perf_counter()
        with self._lock:
            eng = self.ensure_running()
            eng.stdin.write(line)
            eng.stdin.flush()
            cell = int(eng.stdout.readline())
        dt = time.perf_counter() - t0
        er, ec = divmod(cell, GRID)
        res = {"r": er - CENTER_RC, "c": ec - CENTER_RC}
        self._record({"ts": time.time(), "type": "ai_move", "req": req, "move": res, "elapsed_s": round(dt, 4)})
        print(f"[AI] ply={len(board):2d} card={pending['color']} {pending['value']} -> ({res['r']},{res['c']}) in {dt:.2f}s", flush=True)
        return res


class QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def make_handler(host_obj):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=WEB_DIR, **k)

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            path = urlparse(self.path).path.rstrip("/")
            if path != "/ai":
                self._json({"error": "unknown endpoint"}, 404)
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                self._json(host_obj.choose_move(req))
            except Exception as e:
                self._json({"error": str(e)}, 500)

    return Handler


def main():
    p = argparse.ArgumentParser(description="Host the Punto web UI backed by the Grandmaster CPU AI.")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0 for LAN access)")
    p.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="CPU threads for AI (1..24)")
    p.add_argument("--time", type=int, default=3000, help="Max thinking time per move in ms (default: 3000)")
    p.add_argument("--no-dyn", action="store_true", help="Disable dynamic early-stopping on clear moves")
    p.add_argument("--bin", default=DEFAULT_BIN, help="Path to ai/punto_ai binary")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path to TorchScript model")
    p.add_argument("--record", default=None, help="Optional JSONL file path to record all AI moves/positions")
    args = p.parse_args()

    spec = f"gmr3:{args.time}/t4/z1.5/M8" + ("" if args.no_dyn else "/dyn")
    eng = EngineHost(args.bin, args.model, spec, args.threads, args.record)
    atexit.register(eng.close)
    eng.ensure_running()  # pre-warm model before serving

    srv = QuietHTTPServer((args.host, args.port), make_handler(eng))
    print("Punto Grandmaster AI server")
    print(f"  local  : http://localhost:{args.port}/")
    if args.host == "0.0.0.0":
        print(f"  LAN    : http://{lan_ip()}:{args.port}/  (open on phone/tablet on same Wi-Fi)")
    print(f"  engine : {spec} ({args.threads} CPU threads, {os.path.basename(args.model)})")
    if args.record:
        print(f"  record : {args.record}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
