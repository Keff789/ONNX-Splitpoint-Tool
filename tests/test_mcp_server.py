from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from onnx_splitpoint_tool.mcp import tools as mcp_tools
from onnx_splitpoint_tool.mcp.jobs import JobError, JobStore, process_start_ticks
from onnx_splitpoint_tool.mcp.server import McpServer
from onnx_splitpoint_tool.mcp.tools import Context, ToolError, call_tool


def _registry(path: Path) -> Path:
    path.write_text(yaml.safe_dump({
        "schema": "onnx-splitpoint/hardware-setups",
        "schema_version": 2,
        "hardware_setups": [{
            "id": "mcp_test_01",
            "label": "MCP test setup",
            "accelerator": "hailo10",
            "host": {"address": "192.0.2.10", "user": "nx", "port": 22},
            "energy": {"enabled": True, "urecs_address": "192.0.2.11", "backend": "service",
                       "service_url": "http://127.0.0.1:8765", "rig": "Rig_Test"},
        }],
    }, sort_keys=False), encoding="utf-8")
    return path


class RecordingJobs:
    """JobStore stand-in: records the commands instead of running them."""

    def __init__(self, active: list[dict[str, Any]] | None = None) -> None:
        self.started: list[dict[str, Any]] = []
        self._active = active or []
        self.root = Path("/nonexistent")

    def start(self, kind, argv, *, cwd=None, meta=None):
        job = {"id": f"{kind}-1", "kind": kind, "argv": list(argv), "meta": dict(meta or {}), "state": "running",
               "created_at": "now", "result": None}
        self.started.append(job)
        return job

    def active(self, predicate=None):
        return [j for j in self._active if predicate is None or predicate(j)]


@pytest.fixture
def ctx(tmp_path: Path) -> Context:
    return Context(jobs=RecordingJobs(), registry_path=_registry(tmp_path / "hardware_setups.yaml"),
                   runs_root=tmp_path / "runs", python="/usr/bin/python3-test")


def _rpc(server: McpServer, *messages: dict[str, Any]) -> list[dict[str, Any]]:
    out = io.StringIO()
    server.serve(io.StringIO("".join(json.dumps(m) + "\n" for m in messages)), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def _payload(reply: dict[str, Any]) -> tuple[bool, Any]:
    result = reply["result"]
    return result["isError"], json.loads(result["content"][0]["text"])


# ---------- protocol ----------
def test_initialize_list_and_notifications(ctx: Context) -> None:
    replies = _rpc(
        McpServer(ctx),
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "nope"},
    )
    assert [r["id"] for r in replies] == [1, 2, 3]          # no reply to the notification
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert replies[0]["result"]["serverInfo"]["name"] == "onnx-splitpoint-tool"
    tools = {t["name"]: t for t in replies[1]["result"]["tools"]}
    assert {"set_jetson", "measure_energy", "start_campaign", "cancel_job", "get_job"} <= set(tools)
    assert tools["start_campaign"]["annotations"]["destructiveHint"] is True
    assert tools["list_runs"]["annotations"]["readOnlyHint"] is True
    assert tools["set_jetson"]["inputSchema"]["additionalProperties"] is False
    assert replies[2]["error"]["code"] == -32601


def test_parse_error_and_unknown_protocol_version(ctx: Context) -> None:
    out = io.StringIO()
    server = McpServer(ctx)
    server.serve(io.StringIO("{not json\n" + json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}) + "\n"), out)
    first, second = [json.loads(line) for line in out.getvalue().splitlines()]
    assert first["error"]["code"] == -32700
    assert second["result"]["protocolVersion"] == "2025-06-18"


def test_tool_argument_checks(ctx: Context) -> None:
    server = McpServer(ctx)
    replies = _rpc(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "set_jetson",
                                                                       "arguments": {"setup_id": "mcp_test_01"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "set_jetson", "arguments": {
            "setup_id": "mcp_test_01", "state": "on", "force": True}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "set_jetson", "arguments": {
            "setup_id": "other", "state": "on"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
    )
    codes = []
    for reply in replies:
        is_error, payload = _payload(reply)
        assert is_error
        codes.append(payload["error"]["code"])
    assert codes == ["bad_request", "bad_request", "not_found", "not_found"]
    assert ctx.jobs.started == []


# ---------- reading tools ----------
def test_list_setups_reads_the_registry(ctx: Context) -> None:
    out = call_tool(ctx, "list_setups", {})
    setup = next(s for s in out["setups"] if s["id"] == "mcp_test_01")
    assert setup["host"] == "nx@192.0.2.10"
    assert setup["energy"]["backend"] == "service"
    assert setup["energy"]["rig"] == "Rig_Test"


def test_list_and_get_runs(ctx: Context) -> None:
    run_dir = ctx.runs_root / "run_a"
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run_id": "run_a", "profile_id": "smoke", "status": "partial", "technical_status": "partial",
        "quality_decision": "not_evaluated", "scientific_status": "not_evaluated",
        "completion": {"message": "done with gaps", "counts": {"cases": 3}},
        "workflow_stages": {"run_benchmarks": {"status": "completed"}},
        "warnings": ["w1", "w2"],
    }), encoding="utf-8")
    (ctx.runs_root / "not_a_run").mkdir()
    runs = call_tool(ctx, "list_runs", {})["runs"]
    assert [r["run_id"] for r in runs] == ["run_a"]
    run = call_tool(ctx, "get_run", {"run": "run_a"})
    assert run["status"] == "partial"
    assert run["completion"]["counts"] == {"cases": 3}
    assert run["stages"] == {"run_benchmarks": "completed"}
    assert run["warning_count"] == 2
    with pytest.raises(ToolError):
        call_tool(ctx, "get_run", {"run": "../etc"})
    with pytest.raises(ToolError):
        call_tool(ctx, "get_run", {"run": "missing"})


# ---------- controlling tools build the existing command lines ----------
def test_set_jetson_and_calibration_commands(ctx: Context) -> None:
    call_tool(ctx, "set_jetson", {"setup_id": "mcp_test_01", "state": "off"})
    call_tool(ctx, "calibrate_m2_idle", {"setup_id": "mcp_test_01", "measure_s": 20})
    jetson, calib = ctx.jobs.started
    assert jetson["argv"] == ["/usr/bin/python3-test", "-m", "onnx_splitpoint_tool.platform_power_cli",
                              "--registry", str(ctx.registry_path), "set-jetson", "mcp_test_01", "off"]
    assert calib["argv"][-4:] == ["calibrate-m2-idle", "mcp_test_01", "--measure-seconds", "20"]
    for job in ctx.jobs.started:
        assert not any("force" in a for a in job["argv"])
        assert job["meta"]["setup_id"] == "mcp_test_01"
    with pytest.raises(ToolError):
        call_tool(ctx, "set_jetson", {"setup_id": "mcp_test_01", "state": "toggle"})


def test_busy_setup_is_refused(ctx: Context) -> None:
    ctx.jobs = RecordingJobs(active=[{"id": "set_jetson-0", "kind": "set_jetson", "meta": {"setup_id": "mcp_test_01"}}])
    with pytest.raises(ToolError, match="already has a running MCP job"):
        call_tool(ctx, "set_jetson", {"setup_id": "mcp_test_01", "state": "on"})
    assert ctx.jobs.started == []


def test_measure_energy_command(ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnx_splitpoint_tool.energy.config as energy_config
    monkeypatch.setattr(energy_config, "energy_measurements_root", lambda *_a, **_k: tmp_path / "energy")
    out = call_tool(ctx, "measure_energy", {"setup_id": "mcp_test_01", "command": "ssh nx@jetson 'sleep 5'",
                                            "duration_s": 5, "runs": 2, "run_id": "t1"})
    argv = ctx.jobs.started[0]["argv"]
    assert argv[1].endswith("scripts/energy_measurement_cli.py") and argv[2] == "measure"
    assert argv[argv.index("--hardware-setups-file") + 1] == str(ctx.registry_path)
    assert argv[argv.index("--out") + 1] == str(tmp_path / "energy" / "MCP" / "mcp_test_01" / "t1")
    assert argv[argv.index("--command") + 1] == "ssh nx@jetson 'sleep 5'"
    assert argv[argv.index("--runs") + 1] == "2"
    assert out["job"]["kind"] == "measure_energy"
    for bad in ({"duration_s": 0}, {"runs": 21}, {"command": " "}, {"run_id": "../x"}):
        args = {"setup_id": "mcp_test_01", "command": "true", "duration_s": 5, "run_id": "t2", **bad}
        with pytest.raises(ToolError):
            call_tool(ctx, "measure_energy", args)


def test_start_campaign_commands(ctx: Context) -> None:
    call_tool(ctx, "start_campaign", {"profile": "smoke_regression_v1", "only_model": "resnet50",
                                      "require_fresh_run": True, "run_id": "r1"})
    call_tool(ctx, "start_campaign", {"profile": "smoke_regression_v1", "resume": True, "run_id": "r1"})
    fresh, resume = (j["argv"] for j in ctx.jobs.started)
    assert fresh[1:6] == ["-m", "onnx_splitpoint_tool.workflow.run_evaluation", "--profile-driven", "--profile",
                          "smoke_regression_v1"]
    assert fresh[fresh.index("--out") + 1] == str(ctx.runs_root)
    assert "--require-fresh-run" in fresh and fresh[fresh.index("--only-model") + 1] == "resnet50"
    assert resume[-3:] == ["--resume", "--run-id", "r1"]
    assert ctx.jobs.started[0]["meta"]["run_dir"] == str(ctx.runs_root / "r1")
    for job in ctx.jobs.started:
        assert not any("force" in a or a == "--confirm-force-build" for a in job["argv"])
    with pytest.raises(ToolError):
        call_tool(ctx, "start_campaign", {"profile": "p", "resume": True})
    with pytest.raises(ToolError):
        call_tool(ctx, "start_campaign", {"profile": "p", "resume": True, "run_id": "r1", "only_model": "m"})
    ctx.jobs = RecordingJobs(active=[{"id": "campaign-0", "kind": "campaign", "meta": {}}])
    with pytest.raises(ToolError, match="campaign started over MCP"):
        call_tool(ctx, "start_campaign", {"profile": "p"})


# ---------- real detached jobs ----------
def _wait(store: JobStore, job_id: str, states: tuple[str, ...], timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = store.get(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} stayed {store.get(job_id)['state']}")


def test_job_runs_detached_and_reports_its_output(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    code = ("import json,sys; print('progress', file=sys.stderr); "
            "print(json.dumps({'ok': True, 'action': 'jetson_target_ssh_ready', 'physical_rail_state': 'on'}))")
    job = store.start("set_jetson", [sys.executable, "-c", code], meta={"setup_id": "s"})
    assert job["state"] in ("starting", "running", "succeeded")
    done = _wait(store, job["id"], ("succeeded", "failed"))
    assert done["state"] == "succeeded" and done["result"]["returncode"] == 0
    ctx = Context(jobs=store, registry_path=tmp_path / "unused.yaml")
    info = call_tool(ctx, "get_job", {"job_id": job["id"]})
    assert info["output"] == {"ok": True, "action": "jetson_target_ssh_ready", "physical_rail_state": "on"}
    assert "progress" in info["log_tail"]
    assert [j["id"] for j in call_tool(ctx, "list_jobs", {})["jobs"]] == [job["id"]]


def test_cancel_forwards_sigterm_to_the_command(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    marker = tmp_path / "ready"
    code = ("import signal,sys,time,pathlib; "
            "signal.signal(signal.SIGTERM, lambda *a: sys.exit(130)); "
            f"pathlib.Path({str(marker)!r}).touch(); time.sleep(60)")
    job = store.start("campaign", [sys.executable, "-c", code])
    deadline = time.monotonic() + 20
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert marker.exists()
    cancelled = call_tool(Context(jobs=store), "cancel_job", {"job_id": job["id"]})
    assert cancelled["job"]["state"] in ("cancelling", "cancelled")
    done = _wait(store, job["id"], ("cancelled", "failed", "succeeded"))
    assert done["state"] == "cancelled"
    assert done["result"]["returncode"] == 130          # the command's own cooperative exit
    with pytest.raises(JobError):
        store.cancel(job["id"])


def test_failed_lost_and_invalid_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    job = store.start("measure_energy", [sys.executable, "-c", "raise SystemExit(3)"])
    assert _wait(store, job["id"], ("failed",))["result"]["returncode"] == 3
    # a wrapper that disappeared without a result (e.g. machine restart)
    lost_dir = store.root / "set_jetson-lost"
    lost_dir.mkdir()
    (lost_dir / "job.json").write_text(json.dumps({"id": "set_jetson-lost", "kind": "set_jetson", "argv": ["x"],
                                                   "pid": 999_999_999, "pid_start_ticks": 1}), encoding="utf-8")
    assert store.get("set_jetson-lost")["state"] == "lost"
    assert store.active() == []
    for bad in ("", "../x", ".hidden", "missing"):
        with pytest.raises(JobError):
            store.get(bad)
    assert process_start_ticks(999_999_999) is None
