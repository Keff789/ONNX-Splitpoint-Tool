"""Device concurrency benchmark: GPU (TensorRT) and an M.2 accelerator alone, in parallel and as split.

Answers three questions the native split evaluation leaves open:

* What do both devices deliver when each runs a complete model at the same time ("parallel full")?
* How much do they slow each other down (shared memory, host CPU)?
* What are the per-request latencies?

All scenarios use the vendor benchmark tools on the Jetson (``trtexec``, ``hailortcli run2``), so
alone, parallel and split are measured the same way. Host pre- and postprocessing and the transfer
between split stages are not included; the native split runs remain the end-to-end reference.

Pair measurement ("two passes"): each device is measured while the other one runs continuously in
the background, started before and stopped after the measured window. Pass A measures TensorRT
under accelerator load, pass B the accelerator under TensorRT load. Both numbers are therefore
measured under full contention and inside one steady window each.

The remote side is a plain bash script; it prints ``@@BEGIN <window>`` / ``@@END <window>`` lines
so the host can set energy markers in a u.RECS Control session.
"""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

SCHEMA = "onnx-splitpoint/device-concurrency"
SCHEMA_VERSION = 1
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"

_NUM = r"([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)"


# ---------- parsing ----------
def parse_trtexec(text: str) -> dict[str, Any]:
    """Throughput and latency from trtexec's performance summary (TensorRT 8.6 to 10)."""
    out: dict[str, Any] = {}
    m = re.search(r"Throughput:\s*" + _NUM + r"\s*qps", text)
    if m:
        out["qps"] = float(m.group(1))

    def stats(label: str) -> dict[str, float]:
        line = re.search(r"\]\s*" + re.escape(label) + r":\s*(.*)", text)
        if not line:
            return {}
        body = line.group(1)
        res = {}
        for key, name in (("min", "min_ms"), ("max", "max_ms"), ("mean", "mean_ms"), ("median", "median_ms")):
            mm = re.search(r"\b" + key + r"\s*=\s*" + _NUM + r"\s*ms", body)
            if mm:
                res[name] = float(mm.group(1))
        for pm in re.finditer(r"percentile\((" + _NUM + r")%\)\s*=\s*" + _NUM + r"\s*ms", body):
            res[f"p{float(pm.group(1)):g}_ms"] = float(pm.group(3))
        return res

    for label, key in (("Latency", "latency"), ("GPU Compute Time", "gpu_compute"),
                       ("H2D Latency", "h2d"), ("D2H Latency", "d2h"), ("Enqueue Time", "enqueue")):
        s = stats(label)
        if s:
            out[key] = s
    m = re.search(r"Total Host Walltime:\s*" + _NUM + r"\s*s", text)
    if m:
        out["walltime_s"] = float(m.group(1))
    return out


def parse_hailortcli_json(doc: Mapping[str, Any]) -> dict[str, Any]:
    """FPS, overall latency and device power from ``hailortcli run2 -j``."""
    out: dict[str, Any] = {}
    groups = doc.get("network_groups") or []
    if groups:
        g = groups[0]
        if "FPS" in g:
            out["fps"] = float(g["FPS"])
        if "overall_latency" in g:
            out["overall_latency_ms"] = float(g["overall_latency"])
        out["network_group"] = g.get("name")
    for dev in doc.get("devices") or []:
        p = (dev.get("power") or {}).get("average")
        if p:
            out["device_power_w"] = float(str(p).split()[0])
    t = re.match(_NUM, str(doc.get("time_to_run", "")))
    if t:
        out["time_to_run_s"] = float(t.group(1))
    return out


def parse_markers(lines: Iterable[str]) -> list[tuple[str, str]]:
    """("begin"|"end", window) for every marker line of the remote script."""
    out = []
    for line in lines:
        m = re.match(r"^@@(BEGIN|END)\s+(\S+)\s*$", line.strip())
        if m:
            out.append((m.group(1).lower(), m.group(2)))
    return out


# ---------- remote script ----------
@dataclass
class Timing:
    measure_s: int = 20          # measured window per device
    latency_s: int = 8           # extra accelerator run with latency measurement
    warmup_ms: int = 2000        # trtexec warm-up before its window
    lead_s: int = 6              # background start before the measured command
    settle_s: int = 3            # pause between scenarios (thermal and bus quiet)


@dataclass
class Step:
    """One remote scenario. ``trt``/``acc`` are the artifacts that take part."""
    name: str
    kind: str                    # trt | acc | pair
    trt: str | None = None
    acc: str | None = None
    batch: int = 1
    acc_batch: int = 1
    meta: dict[str, Any] = field(default_factory=dict)


def _q(path: str) -> str:
    return shlex.quote(path)


def trt_cmd(engine: str, seconds: int, warmup_ms: int, export: str | None = None) -> str:
    cmd = (f"{TRTEXEC} --loadEngine={_q(engine)} --warmUp={int(warmup_ms)} --duration={int(seconds)} "
           f"--percentile=50,95,99 --avgRuns=10")
    if export:
        cmd += f" --exportTimes={_q(export)}"
    return cmd


def hailo_cmd(hef: str, seconds: int, json_path: str, batch: int = 1, latency: bool = False,
              power: bool = False) -> str:
    flags = ""
    if latency:
        flags += " --measure-overall-latency"
    if power:
        flags += " --measure-power"
    b = f" --batch-size {int(batch)}" if batch and batch > 1 else ""
    return f"hailortcli run2 -t {int(seconds)} -j {_q(json_path)}{flags} set-net {_q(hef)}{b}"


def _measured(cmd: str, log: str, window: str, delay_s: int, length_s: int, rc: str) -> list[str]:
    """Runs cmd and marks a power window inside its steady phase (after loading and warm-up)."""
    return [f"( {cmd} > {log} 2>&1; echo \"{rc}=$?\" ) & M=$!",
            f"sleep {int(delay_s)}", f"mark BEGIN {window}", f"sleep {max(1, int(length_s))}",
            f"mark END {window}", "wait $M"]


def remote_script(step: Step, workdir: str, t: Timing) -> str:
    """Bash for one step; writes <workdir>/<step>/{trt.log,acc_fps.json,acc_lat.json}.

    Power windows (@@BEGIN/@@END) lie inside the measured runs: trtexec after loading and warm-up
    (t.warmup_ms + 3 s), hailortcli after configuring (3 s); both end 1 s before the run."""
    d = f"{workdir}/{step.name}"
    lines = ["set -u", f"mkdir -p {_q(d)}", f"cd {_q(d)}", "mark() { echo \"@@$1 $2\"; }"]
    trt_delay = int(t.warmup_ms / 1000) + 3
    trt_len = t.measure_s - 4
    acc_len = t.measure_s - 4
    trt_measure = _measured(trt_cmd(step.trt, t.measure_s, t.warmup_ms), "trt.log", f"{step.name}.trt",
                            trt_delay, trt_len, "rc_trt") if step.trt else []
    acc_measure = (_measured(hailo_cmd(step.acc, t.measure_s, f"{d}/acc_fps.json", step.acc_batch, power=True),
                             "acc_fps.log", f"{step.name}.acc", 3, acc_len, "rc_acc")
                   + [f"{hailo_cmd(step.acc, t.latency_s, f'{d}/acc_lat.json', step.acc_batch, latency=True)}"
                      " > acc_lat.log 2>&1"]) if step.acc else []
    stop_bg = "kill -INT $BG 2>/dev/null; pkill -INT -P $BG 2>/dev/null; wait $BG 2>/dev/null"
    if step.kind == "trt":
        lines += trt_measure
    elif step.kind == "acc":
        lines += acc_measure
    elif step.kind == "pair":
        trt_total = t.measure_s + int(t.warmup_ms / 1000) + 5
        acc_total = t.measure_s + t.latency_s + 8
        bg_acc = hailo_cmd(step.acc, trt_total + t.lead_s + 10, f"{d}/bg_acc.json", step.acc_batch)
        bg_trt = trt_cmd(step.trt, acc_total + t.lead_s + 10, 0)
        lines += ([f"( {bg_acc} > bg_acc.log 2>&1 ) & BG=$!", f"sleep {int(t.lead_s)}"] + trt_measure
                  + [stop_bg, f"sleep {int(t.settle_s)}",
                     f"( {bg_trt} > bg_trt.log 2>&1 ) & BG=$!", f"sleep {int(t.lead_s)}"] + acc_measure
                  + [stop_bg])
    else:
        raise ValueError(f"unknown step kind {step.kind!r}")
    lines.append(f"sleep {int(t.settle_s)}")
    return "\n".join(lines) + "\n"


# ---------- evaluation ----------
def step_result(step: Step, trt_log: str | None, acc_fps: Mapping | None, acc_lat: Mapping | None) -> dict:
    """Per step: images/s and latency per device; for pair steps also sum and min (split pipeline)."""
    res: dict[str, Any] = {"step": step.name, "kind": step.kind, "batch": step.batch,
                           "acc_batch": step.acc_batch, **step.meta}
    if trt_log is not None:
        p = parse_trtexec(trt_log)
        if "qps" in p:
            p["images_per_s"] = p["qps"] * step.batch
        res["trt"] = p
    if acc_fps is not None or acc_lat is not None:
        a = parse_hailortcli_json(acc_fps or {})
        if acc_lat:
            a["overall_latency_ms"] = parse_hailortcli_json(acc_lat).get("overall_latency_ms")
        if "fps" in a:
            a["images_per_s"] = a["fps"]          # hailortcli counts frames, also with --batch-size
        res["acc"] = a
    t = (res.get("trt") or {}).get("images_per_s")
    a = (res.get("acc") or {}).get("images_per_s")
    if step.kind == "pair" and t and a:
        res["sum_images_per_s"] = t + a
        res["min_images_per_s"] = min(t, a)
    return res


def contention(alone: Mapping, together: Mapping, device: str) -> float | None:
    """Throughput under load relative to alone (1.0 = no slowdown)."""
    x = (alone.get(device) or {}).get("images_per_s")
    y = (together.get(device) or {}).get("images_per_s")
    return y / x if x and y else None


def document(host: str, setup: str, steps: list[dict], extra: Mapping | None = None) -> dict:
    return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "host": host, "setup": setup,
            "results": steps, **(extra or {})}


def dumps(doc: Mapping) -> str:
    return json.dumps(doc, indent=1, sort_keys=False)
