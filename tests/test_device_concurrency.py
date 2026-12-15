import json
import subprocess
import sys
from pathlib import Path

import pytest

from onnx_splitpoint_tool import device_concurrency as dc

ROOT = Path(__file__).resolve().parents[1]

TRTEXEC_LOG = """\
[12/14/2026-20:10:10] [I] === Performance summary ===
[12/14/2026-20:10:10] [I] Throughput: 88.7598 qps
[12/14/2026-20:10:10] [I] Latency: min = 11.4976 ms, max = 11.6726 ms, mean = 11.5953 ms, median = 11.5942 ms, percentile(50%) = 11.5942 ms, percentile(95%) = 11.6169 ms, percentile(99%) = 11.6475 ms
[12/14/2026-20:10:10] [I] Enqueue Time: min = 1.61768 ms, max = 2.0813 ms, mean = 1.67783 ms, median = 1.66895 ms, percentile(50%) = 1.66895 ms, percentile(95%) = 1.72607 ms, percentile(99%) = 1.82947 ms
[12/14/2026-20:10:10] [I] H2D Latency: min = 0.334961 ms, max = 0.397461 ms, mean = 0.347852 ms, median = 0.347168 ms, percentile(50%) = 0.347168 ms, percentile(95%) = 0.354492 ms, percentile(99%) = 0.363281 ms
[12/14/2026-20:10:10] [I] GPU Compute Time: min = 11.1494 ms, max = 11.3079 ms, mean = 11.2388 ms, median = 11.2378 ms, percentile(50%) = 11.2378 ms, percentile(95%) = 11.26 ms, percentile(99%) = 11.2827 ms
[12/14/2026-20:10:10] [I] D2H Latency: min = 0.00390625 ms, max = 0.015625 ms, mean = 0.00857038 ms, median = 0.00756836 ms, percentile(50%) = 0.00756836 ms, percentile(95%) = 0.0114746 ms, percentile(99%) = 0.0151367 ms
[12/14/2026-20:10:10] [I] Total Host Walltime: 5.0248 s
"""

HAILO_FPS = {"network_groups": [{"name": "yolo26m_full", "FPS": "45.582822"}], "time_to_run": "5.00 seconds",
             "devices": [{"device_id": "0004:01:00.0", "power": {"average": "2.978189 W"}}]}
HAILO_LAT = {"network_groups": [{"name": "yolo26m_full", "overall_latency": 29.133681}], "time_to_run": "5.00 seconds"}


def test_parse_trtexec_summary():
    p = dc.parse_trtexec(TRTEXEC_LOG)
    assert p["qps"] == pytest.approx(88.7598)
    assert p["latency"]["median_ms"] == pytest.approx(11.5942)
    assert p["latency"]["p95_ms"] == pytest.approx(11.6169) and p["latency"]["p99_ms"] == pytest.approx(11.6475)
    assert p["gpu_compute"]["mean_ms"] == pytest.approx(11.2388)
    assert p["h2d"]["p50_ms"] == pytest.approx(0.347168)
    assert p["walltime_s"] == pytest.approx(5.0248)
    assert dc.parse_trtexec("no summary") == {}


def test_parse_hailortcli_json():
    p = dc.parse_hailortcli_json(HAILO_FPS)
    assert p["fps"] == pytest.approx(45.582822) and p["device_power_w"] == pytest.approx(2.978189)
    assert p["time_to_run_s"] == 5.0
    assert dc.parse_hailortcli_json(HAILO_LAT)["overall_latency_ms"] == pytest.approx(29.133681)


def test_markers():
    lines = ["noise", "@@BEGIN m.pair.r1.trt", "rc_trt=0", "@@END m.pair.r1.trt "]
    assert dc.parse_markers(lines) == [("begin", "m.pair.r1.trt"), ("end", "m.pair.r1.trt")]


def test_pair_script_measures_each_device_under_the_other_ones_load():
    t = dc.Timing(measure_s=20, latency_s=8, warmup_ms=2000, lead_s=6, settle_s=3)
    s = dc.remote_script(dc.Step("m.pair.r1", "pair", trt="/e/full.engine", acc="/h/full.hef"), "/w", t)
    lines = s.splitlines()
    i_bg_acc = next(i for i, l in enumerate(lines) if "bg_acc.json" in l)
    i_trt = next(i for i, l in enumerate(lines) if "--loadEngine=/e/full.engine --warmUp=2000" in l)
    i_bg_trt = next(i for i, l in enumerate(lines) if "--warmUp=0" in l)
    i_acc = next(i for i, l in enumerate(lines) if "acc_fps.json" in l)
    assert i_bg_acc < i_trt < i_bg_trt < i_acc
    # background runs outlast the measured ones (start lead + run + loading)
    assert "-t 43 " in lines[i_bg_acc] and "--duration=52" in lines[i_bg_trt]
    assert s.count("@@$1 $2") == 1 and s.count("mark BEGIN") == 2 and s.count("mark END") == 2
    assert "--measure-overall-latency" in s and "--measure-power" in s


def test_power_window_lies_inside_the_measured_run():
    t = dc.Timing(measure_s=20, warmup_ms=2000)
    s = dc.remote_script(dc.Step("m.trt.r1", "trt", trt="/e.engine"), "/w", t)
    lines = s.splitlines()
    i = lines.index("mark BEGIN m.trt.r1.trt")
    assert lines[i - 1] == "sleep 5" and lines[i + 1] == "sleep 16"     # after load+warm-up, ends 1 s early


def test_paths_are_quoted_and_unknown_kind_fails():
    s = dc.remote_script(dc.Step("x", "acc", acc="/a b/m.hef", acc_batch=4), "/w", dc.Timing())
    assert "'/a b/m.hef' --batch-size 4" in s
    with pytest.raises(ValueError):
        dc.remote_script(dc.Step("x", "nope"), "/w", dc.Timing())


def test_step_result_pair_and_batch():
    st = dc.Step("m.pair.r1", "pair", trt="e", acc="h", meta={"model": "m"})
    r = dc.step_result(st, TRTEXEC_LOG, HAILO_FPS, HAILO_LAT)
    assert r["sum_images_per_s"] == pytest.approx(88.7598 + 45.582822)
    assert r["min_images_per_s"] == pytest.approx(45.582822)
    assert r["acc"]["overall_latency_ms"] == pytest.approx(29.133681) and r["model"] == "m"
    b = dc.step_result(dc.Step("m.b4", "trt", trt="e", batch=4), TRTEXEC_LOG, None, None)
    assert b["trt"]["images_per_s"] == pytest.approx(4 * 88.7598)
    alone = {"trt": {"images_per_s": 100.0}}
    assert dc.contention(alone, {"trt": {"images_per_s": 90.0}}, "trt") == pytest.approx(0.9)
    assert dc.contention(alone, {}, "trt") is None


def test_cli_dry_run_lists_scenarios(tmp_path):
    cfg = {"host": "nx@h", "setup": "s", "workdir": "/w",
           "models": {"m": {"trt_full_fp16": "/f.engine", "acc_full": "/f.hef", "trt_part2": "/p2.engine",
                            "acc_part1": "/p1.hef", "split_case": "b001", "trt_full_fp16_b4": "/f4.engine"}}}
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    p = subprocess.run([sys.executable, str(ROOT / "scripts/device_concurrency_benchmark.py"), "--config",
                        str(tmp_path / "c.json"), "--out", str(tmp_path / "o"), "--reps", "1", "--dry-run"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    names = [l[2:] for l in p.stdout.splitlines() if l.startswith("# ")]
    assert names == ["m.trt_full_fp16.r1", "m.acc_full.r1", "m.pair_full_fp16.r1", "m.trt_part2.r1",
                     "m.acc_part1.r1", "m.pair_split.r1", "m.trt_full_fp16_b4.r1", "m.acc_full_b4.r1",
                     "m.acc_full_b8.r1"]
