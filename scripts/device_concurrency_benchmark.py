#!/usr/bin/env python3
"""Run the device concurrency benchmark on a Jetson (see onnx_splitpoint_tool/device_concurrency.py).

Configuration (JSON):

    {"host": "nx@192.168.0.145", "setup": "orin_nx_hailo10_01", "accelerator": "hailo",
     "service_url": "http://127.0.0.1:8765", "rig": "Orin_Hailo10",          # optional: energy
     "workdir": "/home/nx/concurrency_runs/<run>",
     "models": {"yolo26m": {"trt_full_fp16": "...engine", "trt_full_int8": "...engine",
                            "trt_full_fp16_b4": "...engine", "acc_full": "...hef",
                            "split_case": "b043", "trt_part2": "...engine", "acc_part1": "...hef"}}}

Scenarios per model (missing artifacts are skipped): alone (trt_full_fp16, acc_full, trt_part2,
acc_part1, trt_full_int8, batch variants), pair_full_fp16, pair_full_int8, pair_split.
Results: <out>/results.jsonl (one line per step) and <out>/raw/<step>/ (logs and JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx_splitpoint_tool import device_concurrency as dc  # noqa: E402

BATCHES = (4, 8)


def steps_for(model: str, m: dict, rep: int, scenarios: set[str] | None) -> list[dc.Step]:
    s: list[dc.Step] = []

    def add(name, kind, **kw):
        if scenarios is None or name in scenarios:
            s.append(dc.Step(f"{model}.{name}.r{rep}", kind, meta={"model": model, "scenario": name,
                                                                     "rep": rep, **kw.pop("meta", {})}, **kw))
    case = {"split_case": m.get("split_case")}
    if m.get("trt_full_fp16"):
        add("trt_full_fp16", "trt", trt=m["trt_full_fp16"])
    if m.get("acc_full"):
        add("acc_full", "acc", acc=m["acc_full"])
    if m.get("trt_full_fp16") and m.get("acc_full"):
        add("pair_full_fp16", "pair", trt=m["trt_full_fp16"], acc=m["acc_full"])
    if m.get("trt_full_int8"):
        add("trt_full_int8", "trt", trt=m["trt_full_int8"])
        if m.get("acc_full"):
            add("pair_full_int8", "pair", trt=m["trt_full_int8"], acc=m["acc_full"])
    if m.get("trt_part2"):
        add("trt_part2", "trt", trt=m["trt_part2"], meta=case)
    if m.get("acc_part1"):
        add("acc_part1", "acc", acc=m["acc_part1"], meta=case)
    if m.get("trt_part2") and m.get("acc_part1"):
        add("pair_split", "pair", trt=m["trt_part2"], acc=m["acc_part1"], meta=case)
    for b in BATCHES:
        if m.get(f"trt_full_fp16_b{b}"):
            add(f"trt_full_fp16_b{b}", "trt", trt=m[f"trt_full_fp16_b{b}"], batch=b)
        if m.get(f"trt_full_int8_b{b}"):
            add(f"trt_full_int8_b{b}", "trt", trt=m[f"trt_full_int8_b{b}"], batch=b)
        if m.get("acc_full"):
            add(f"acc_full_b{b}", "acc", acc=m["acc_full"], acc_batch=b)
    return s


# ---------- u.RECS Control session (energy, optional) ----------
def _api(url, method="GET", body=None, timeout=120):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


class Energy:
    def __init__(self, service_url: str | None, rig: str | None):
        self.base = f"{service_url.rstrip('/')}/api/v1" if service_url and rig else None
        self.rig, self.session = rig, None

    def start(self, label):
        if self.base:
            self.session = _api(f"{self.base}/sessions", "POST", {"rig": self.rig, "label": label})["session"]

    def mark(self, kind, name):
        if self.session:
            try:
                _api(f"{self.base}/sessions/{self.session}/markers", "POST", {"name": name, "kind": kind}, 10)
            except Exception as e:  # energy is optional; never break the run for a marker
                print(f"marker {kind} {name}: {e}", file=sys.stderr)

    def stop(self) -> dict[str, dict]:
        if not self.session:
            return {}
        res = _api(f"{self.base}/sessions/{self.session}/stop", "POST", {"wait": True}, 600)
        res = res.get("result", res)
        out = {}
        for w in res.get("windows") or []:
            ch = (w.get("channels") or {}).get("system") or {}
            out[w.get("name")] = {k: ch.get(k) for k in ("mean_w", "energy_j", "duration_s", "quality",
                                                          "valid_for_final_energy", "method")}
            out[w.get("name")]["session"] = self.session
        self.session = None
        return out


# ---------- remote execution ----------
def run_step(cfg, step: dc.Step, timing: dc.Timing, energy: Energy, raw: Path) -> dict:
    script = dc.remote_script(step, cfg["workdir"], timing)
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", cfg["host"], "bash", "-s"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    p.stdin.write(script)
    p.stdin.close()
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip("\n"))
        for kind, name in dc.parse_markers([line]):
            energy.mark(kind, name)
    rc = p.wait()
    d = f"{cfg['workdir']}/{step.name}"
    dst = raw / step.name
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", "-r", f"{cfg['host']}:{d}/.", str(dst)], check=False)
    (dst / "remote_stdout.txt").write_text("\n".join(lines) + "\n")
    (dst / "script.sh").write_text(script)

    def read(name):
        f = dst / name
        return f.read_text(errors="replace") if f.exists() else None

    def rjson(name):
        t = read(name)
        try:
            return json.loads(t) if t else None
        except ValueError:
            return None
    res = dc.step_result(step, read("trt.log") if step.trt else None,
                         rjson("acc_fps.json") if step.acc else None, rjson("acc_lat.json") if step.acc else None)
    res["ssh_rc"] = rc
    res["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--measure-s", type=int, default=20)
    ap.add_argument("--latency-s", type=int, default=8)
    ap.add_argument("--no-energy", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the remote scripts only")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    timing = dc.Timing(measure_s=a.measure_s, latency_s=a.latency_s)
    energy = Energy(None if a.no_energy else cfg.get("service_url"), cfg.get("rig"))
    models = a.models or list(cfg["models"])
    scen = set(a.scenarios) if a.scenarios else None
    (out / "config.json").write_text(json.dumps({**cfg, "timing": timing.__dict__, "reps": a.reps,
                                                 "models_run": models, "scenarios": a.scenarios}, indent=1))
    results = out / "results.jsonl"
    for rep in range(1, a.reps + 1):
        for model in models:
            steps = steps_for(model, cfg["models"][model], rep, scen)
            if a.dry_run:
                for st in steps:
                    print(f"# {st.name}\n{dc.remote_script(st, cfg['workdir'], timing)}")
                continue
            energy.start(f"concurrency {model} r{rep}")
            rows = []
            try:
                for st in steps:
                    print(f"[{time.strftime('%H:%M:%S')}] {st.name}", flush=True)
                    rows.append(run_step(cfg, st, timing, energy, out / "raw"))
            finally:
                windows = energy.stop()
            for r in rows:
                for dev in ("trt", "acc"):
                    w = windows.get(f"{r['step']}.{dev}")
                    if w and dev in r:
                        r[dev]["system_power"] = w
                with results.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                t = (r.get("trt") or {}).get("images_per_s")
                acc = (r.get("acc") or {}).get("images_per_s")
                print(f"    {r['step']}: trt={t and round(t, 1)} acc={acc and round(acc, 1)}"
                      f" sum={r.get('sum_images_per_s') and round(r['sum_images_per_s'], 1)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
