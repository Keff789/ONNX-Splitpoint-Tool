"""Tools of the MCP server: read the platform and runs, start and cancel measurements and runs.

Reading tools answer directly.  Every tool that switches hardware, measures or
starts a run starts a detached job (``jobs.py``) with one of the tool's existing
command lines, returns its id at once, and is followed with ``get_job``.  Force
options (force builds, ``--force-active-workflow``, forced stages) are never
passed; the tool's locks and interlocks decide whether a job may proceed.
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .jobs import REPO_ROOT, JobError, JobStore


class ToolError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def to_json(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": str(self)}}


@dataclass
class Context:
    jobs: JobStore
    registry_path: Path | None = None       # None: ~/.onnx_splitpoint_tool/hardware_setups.yaml
    runs_root: Path | None = None           # None: <working dir>/EvaluationRuns
    python: str = field(default_factory=lambda: sys.executable)

    def registry_file(self) -> Path:
        if self.registry_path is not None:
            return Path(self.registry_path).expanduser()
        from ..energy.config import default_registry_path
        return default_registry_path()

    def evaluation_runs_root(self) -> Path:
        if self.runs_root is not None:
            return Path(self.runs_root).expanduser()
        from ..energy.config import configured_workdir_root
        from ..workdir import ensure_workdir
        return Path(ensure_workdir(configured_workdir_root(None)).evaluation_runs)


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    required: tuple[str, ...]
    handler: Callable[..., Any]
    controls: bool = False      # switches hardware, measures or starts/stops work

    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": self.properties, "required": list(self.required),
                "additionalProperties": False}

    def annotations(self) -> dict[str, Any]:
        if self.controls:
            return {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True}
        return {"readOnlyHint": True, "openWorldHint": True}


_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_STATES = ("on", "off")


# ---------- helpers ----------
def _registry(ctx: Context) -> dict[str, Any]:
    from ..energy.config import load_hardware_registry
    return load_hardware_registry(ctx.registry_file())


def _setup_ids(ctx: Context) -> list[str]:
    return [str(s.get("id")) for s in _registry(ctx).get("hardware_setups") or [] if isinstance(s, Mapping)]


def _require_setup(ctx: Context, setup_id: str) -> str:
    setup_id = str(setup_id or "").strip()
    known = _setup_ids(ctx)
    if setup_id not in known:
        raise ToolError("not_found", f"unknown setup {setup_id!r}; known: {', '.join(known)}")
    return setup_id


def _busy_with_setup(ctx: Context, setup_id: str) -> None:
    busy = ctx.jobs.active(lambda j: (j.get("meta") or {}).get("setup_id") == setup_id)
    if busy:
        raise ToolError("busy", f"setup {setup_id} already has a running MCP job: {busy[0]['id']} ({busy[0]['kind']})")


def _start(ctx: Context, kind: str, argv: list[str], meta: Mapping[str, Any]) -> dict[str, Any]:
    job = ctx.jobs.start(kind, argv, cwd=REPO_ROOT, meta=meta)
    return {"job": _job_brief(job), "next": "follow with get_job(job_id); cancel_job stops it cooperatively"}


def _job_brief(job: Mapping[str, Any]) -> dict[str, Any]:
    return {k: job.get(k) for k in ("id", "kind", "state", "created_at", "meta", "result")}


def _json_from_stdout(text: str) -> Any:
    """The JSON document a CLI printed (the last top-level object in stdout)."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    start = text.rfind("\n{")
    while start >= 0:
        try:
            return json.loads(text[start + 1:])
        except ValueError:
            start = text.rfind("\n{", 0, start)
    return None


_MEASURE_KEYS = (
    "ok", "status", "final_energy_gate_status", "valid_postprocessed_runs", "requested_valid_repeat_count",
    "avg_energy_total_j", "avg_power_w", "full_system_scope_calibration_status",
    "full_system_current_scale_verification_status", "full_system_current_scale_factor_applied",
    "service_calibration_pinned", "service_calibration_applied_run_count",
    "accelerator_idle_correction_applied", "accelerator_idle_w_applied", "raw_input_energy_provenance_status",
)


def _summarize_measurement(payload: Mapping[str, Any]) -> dict[str, Any]:
    m = payload.get("measurement") if isinstance(payload.get("measurement"), Mapping) else payload
    out = {k: m.get(k) for k in _MEASURE_KEYS if k in m}
    stats = ((m.get("repeat_statistics") or {}).get("avg_power_w") or {})
    if stats:
        out["avg_power_w_statistics"] = {k: stats.get(k) for k in
                                         ("n", "mean", "sample_stddev", "ci_low", "ci_high",
                                          "coefficient_of_variation_percent")}
    runs = []
    for r in m.get("runs") or []:
        if isinstance(r, Mapping):
            runs.append({k: r.get(k) for k in ("status", "energy_total_j", "avg_power_w", "active_duration_s",
                                               "final_energy_gate_status", "energy_window_alignment_status",
                                               "service_calibration_status")})
    if runs:
        out["runs"] = runs
    for k in ("out_dir", "output_dir", "run_dir"):
        if m.get(k):
            out[k] = m.get(k)
    return out


def _manifest_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: manifest.get(k) for k in ("run_id", "run_dir", "profile_id", "status", "technical_status",
                                        "quality_decision", "scientific_status", "scientific_pass",
                                        "created_at", "updated_at", "model_count")}
    completion = manifest.get("completion")
    if isinstance(completion, Mapping):
        out["completion"] = {k: completion.get(k) for k in ("message", "status", "counts") if k in completion}
    stages = manifest.get("workflow_stages")
    if isinstance(stages, Mapping):
        out["stages"] = {name: (st.get("status") if isinstance(st, Mapping) else st) for name, st in stages.items()}
    elif isinstance(stages, list):
        out["stages"] = {str(st.get("name") or i): st.get("status") for i, st in enumerate(stages)
                         if isinstance(st, Mapping)}
    warnings = manifest.get("warnings")
    if isinstance(warnings, list) and warnings:
        out["warnings"] = [str(w)[:300] for w in warnings[:20]]
        out["warning_count"] = len(warnings)
    return out


def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_run_dir(ctx: Context, run: str) -> Path:
    text = str(run or "").strip()
    if not text:
        raise ToolError("bad_request", "run (run id or run directory) is required")
    path = Path(text).expanduser()
    if not path.is_absolute():
        if not _RUN_ID.match(text):
            raise ToolError("bad_request", f"invalid run id {text!r}")
        path = ctx.evaluation_runs_root() / text
    if not (path / "run_manifest.json").is_file():
        raise ToolError("not_found", f"no run_manifest.json in {path}")
    return path


# ---------- reading tools ----------
def list_setups(ctx: Context) -> dict[str, Any]:
    reg = _registry(ctx)
    out = []
    for s in reg.get("hardware_setups") or []:
        if not isinstance(s, Mapping):
            continue
        host = s.get("host") if isinstance(s.get("host"), Mapping) else {}
        energy = s.get("energy") if isinstance(s.get("energy"), Mapping) else {}
        out.append({
            "id": s.get("id"), "label": s.get("label"), "accelerator": s.get("accelerator"),
            "host": f"{host.get('user', '')}@{host.get('address', '')}".strip("@"),
            "energy": {k: energy.get(k) for k in (
                "enabled", "urecs_address", "backend", "rig", "service_calibration", "accelerator_idle_w",
                "full_system_current_scale_factor")},
        })
    return {"registry": str(ctx.registry_file()), "setups": out,
            "groups": reg.get("hardware_groups") or {}}


def platform_status(ctx: Context, setup_id: str) -> dict[str, Any]:
    from ..platform_power import probe_platform_status
    setup_id = _require_setup(ctx, setup_id)
    return probe_platform_status(setup_id, registry_path=ctx.registry_file()).to_dict()


def check_energy(ctx: Context, setup_id: str) -> dict[str, Any]:
    from ..energy.collector import check_energy_environment
    from ..energy.config import energy_defaults_from_registry, energy_setup_from_registry
    setup_id = _require_setup(ctx, setup_id)
    reg = _registry(ctx)
    result = check_energy_environment(energy_defaults_from_registry(reg), energy_setup_from_registry(reg, setup_id))
    result.pop("path_used", None)
    return result


def list_profiles(ctx: Context) -> dict[str, Any]:
    from ..benchmark.evaluation_profiles import list_available_evaluation_profiles
    return {"profiles": list_available_evaluation_profiles()}


def list_runs(ctx: Context, limit: int = 20, root: str = "") -> dict[str, Any]:
    base = Path(root).expanduser() if root else ctx.evaluation_runs_root()
    rows = []
    if base.is_dir():
        dirs = sorted((p for p in base.iterdir() if (p / "run_manifest.json").is_file()),
                      key=lambda p: (p / "run_manifest.json").stat().st_mtime, reverse=True)
        for p in dirs[: max(1, min(int(limit), 200))]:
            m = _read_manifest(p) or {}
            rows.append({k: m.get(k) for k in ("run_id", "profile_id", "status", "technical_status",
                                               "quality_decision", "scientific_status", "updated_at")}
                        | {"run_dir": str(p)})
    return {"root": str(base), "runs": rows}


def get_run(ctx: Context, run: str) -> dict[str, Any]:
    run_dir = _resolve_run_dir(ctx, run)
    manifest = _read_manifest(run_dir)
    if manifest is None:
        raise ToolError("unreadable", f"run_manifest.json in {run_dir} is not readable JSON")
    out = _manifest_summary(manifest)
    out["run_dir"] = str(run_dir)
    return out


def list_jobs(ctx: Context, limit: int = 20) -> dict[str, Any]:
    return {"root": str(ctx.jobs.root), "jobs": [_job_brief(j) for j in ctx.jobs.list(limit=limit)]}


def get_job(ctx: Context, job_id: str, tail_lines: int = 30) -> dict[str, Any]:
    job = ctx.jobs.get(job_id)
    out = _job_brief(job)
    out["argv"] = job.get("argv")
    out["dir"] = job.get("dir")
    out["log_tail"] = ctx.jobs.tail(job_id, "stderr", tail_lines) + ctx.jobs.tail(job_id, "stdout", tail_lines)
    out["log_tail"] = out["log_tail"][-max(1, int(tail_lines)):]
    if job["state"] in ("succeeded", "failed", "cancelled"):
        kind = job.get("kind")
        if kind == "campaign":
            run_dir = (job.get("meta") or {}).get("run_dir") or ""
            for line in ctx.jobs.tail(job_id, "stdout", 400):
                if line.startswith("[done]") and ": " in line:
                    run_dir = line.rsplit(": ", 1)[1].strip()
            if run_dir and (Path(run_dir) / "run_manifest.json").is_file():
                out["run"] = _manifest_summary(_read_manifest(Path(run_dir)) or {}) | {"run_dir": run_dir}
        else:
            payload = _json_from_stdout(ctx.jobs.stdout_text(job_id))
            if isinstance(payload, Mapping):
                out["output"] = _summarize_measurement(payload) if kind == "measure_energy" else _platform_summary(payload)
    elif job.get("kind") == "campaign":
        run_dir = (job.get("meta") or {}).get("run_dir") or ""
        if run_dir and (Path(run_dir) / "run_manifest.json").is_file():
            out["run"] = _manifest_summary(_read_manifest(Path(run_dir)) or {}) | {"run_dir": run_dir}
    return out


def _platform_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("ok", "action", "physical_rail_state", "saved", "status", "accelerator_idle_power_w",
            "idle_power_without_m2_w", "idle_power_with_m2_w", "output_dir", "error")
    out = {k: payload.get(k) for k in keys if k in payload}
    after = payload.get("after")
    if isinstance(after, Mapping):
        out["after"] = {k: after.get(k) for k in ("jetson_ssh_ready", "m2_present", "urecs_reachable")}
    return out or {k: v for k, v in payload.items() if not isinstance(v, (dict, list))}


# ---------- controlling tools (jobs) ----------
def _platform_argv(ctx: Context, *args: str) -> list[str]:
    return [ctx.python, "-m", "onnx_splitpoint_tool.platform_power_cli", "--registry", str(ctx.registry_file()),
            *args]


def set_jetson(ctx: Context, setup_id: str, state: str) -> dict[str, Any]:
    setup_id = _require_setup(ctx, setup_id)
    if state not in _STATES:
        raise ToolError("bad_request", "state must be 'on' or 'off'")
    _busy_with_setup(ctx, setup_id)
    return _start(ctx, "set_jetson", _platform_argv(ctx, "set-jetson", setup_id, state),
                  {"setup_id": setup_id, "state": state})


def calibrate_m2_idle(ctx: Context, setup_id: str, stabilize_s: float | None = None,
                      measure_s: float | None = None) -> dict[str, Any]:
    setup_id = _require_setup(ctx, setup_id)
    _busy_with_setup(ctx, setup_id)
    args = ["calibrate-m2-idle", setup_id]
    if stabilize_s is not None:
        args += ["--stabilize-seconds", f"{float(stabilize_s):g}"]
    if measure_s is not None:
        args += ["--measure-seconds", f"{float(measure_s):g}"]
    return _start(ctx, "calibrate_m2_idle", _platform_argv(ctx, *args), {"setup_id": setup_id})


def measure_energy(ctx: Context, setup_id: str, command: str, duration_s: float, runs: int = 3,
                   run_id: str = "", timeout_s: float = 600.0) -> dict[str, Any]:
    from ..energy.config import energy_measurements_root
    setup_id = _require_setup(ctx, setup_id)
    command = str(command or "").strip()
    if not command:
        raise ToolError("bad_request", "command is required (runs on this computer; reach the Jetson with ssh)")
    if not 1 <= float(duration_s) <= 3600:
        raise ToolError("bad_request", "duration_s must be within 1..3600")
    if not 1 <= int(runs) <= 20:
        raise ToolError("bad_request", "runs must be within 1..20")
    run_id = str(run_id or "").strip() or f"mcp-{time.strftime('%Y%m%d-%H%M%S')}"
    if not _RUN_ID.match(run_id):
        raise ToolError("bad_request", f"invalid run_id {run_id!r}")
    _busy_with_setup(ctx, setup_id)
    out_dir = energy_measurements_root() / "MCP" / setup_id / run_id
    if out_dir.exists():
        raise ToolError("exists", f"{out_dir} exists already; choose another run_id")
    argv = [ctx.python, str(REPO_ROOT / "scripts" / "energy_measurement_cli.py"), "measure",
            "--setup-id", setup_id, "--hardware-setups-file", str(ctx.registry_file()),
            "--out", str(out_dir), "--run-id", run_id, "--command", command,
            "--duration", f"{float(duration_s):g}", "--runs", str(int(runs)), "--timeout", f"{float(timeout_s):g}"]
    return _start(ctx, "measure_energy", argv,
                  {"setup_id": setup_id, "run_id": run_id, "out_dir": str(out_dir), "command": command})


def start_campaign(ctx: Context, profile: str, run_id: str = "", resume: bool = False, only_model: str = "",
                   models_root: str = "", require_fresh_run: bool = False, out: str = "") -> dict[str, Any]:
    profile = str(profile or "").strip()
    if not profile:
        raise ToolError("bad_request", "profile is required (list_profiles)")
    run_id = str(run_id or "").strip()
    if run_id and not _RUN_ID.match(run_id):
        raise ToolError("bad_request", f"invalid run_id {run_id!r}")
    if resume and not run_id:
        raise ToolError("bad_request", "resume needs the run_id of the run to continue")
    if resume and (only_model or models_root or require_fresh_run):
        raise ToolError("bad_request", "resume restores the run's own options; only profile and run_id apply")
    busy = ctx.jobs.active(lambda j: j.get("kind") == "campaign")
    if busy:
        raise ToolError("busy", f"a campaign started over MCP is still running: {busy[0]['id']}")
    out_root = Path(out).expanduser() if out else ctx.evaluation_runs_root()
    argv = [ctx.python, "-m", "onnx_splitpoint_tool.workflow.run_evaluation", "--profile-driven",
            "--profile", profile, "--out", str(out_root)]
    if resume:
        argv += ["--resume", "--run-id", run_id]
    else:
        if run_id:
            argv += ["--run-id", run_id]
        if models_root:
            argv += ["--models-root", str(Path(models_root).expanduser())]
        if only_model:
            argv += ["--only-model", str(only_model)]
        if require_fresh_run:
            argv.append("--require-fresh-run")
    meta = {"profile": profile, "out": str(out_root), "resume": bool(resume)}
    if run_id:
        meta["run_id"] = run_id
        meta["run_dir"] = str(out_root / run_id)
    return _start(ctx, "campaign", argv, meta)


def cancel_job(ctx: Context, job_id: str) -> dict[str, Any]:
    job = ctx.jobs.cancel(job_id)
    return {"job": _job_brief(job),
            "note": "SIGTERM sent; the command ends cooperatively (a run finishes its current step and records "
                    "the cancellation). Follow with get_job."}


# ---------- table ----------
_SETUP = {"setup_id": {"type": "string", "description": "hardware setup id (list_setups)"}}

TOOLS: list[Tool] = [
    Tool("list_setups", "Hardware setups of hardware_setups.yaml: accelerator, Jetson host, u.RECS address, energy "
         "backend/rig, pinned service calibration, M.2 idle and FS scale values.", {}, (), list_setups),
    Tool("platform_status", "One bounded status probe of a setup: u.RECS reachable (ICMP), Jetson SSH ready, "
         "accelerator present on M.2. Changes nothing.", _SETUP, ("setup_id",), platform_status),
    Tool("check_energy", "Checks the energy chain of a setup (collector, power_calculations, u.RECS Control service, "
         "rig and its calibration). Changes nothing.", _SETUP, ("setup_id",), check_energy),
    Tool("list_profiles", "Evaluation profiles that start_campaign accepts.", {}, (), list_profiles),
    Tool("list_runs", "EvaluationRuns (newest first) with status and decisions from run_manifest.json.",
         {"limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20},
          "root": {"type": "string", "description": "other runs root (default: working dir EvaluationRuns)"}},
         (), list_runs),
    Tool("get_run", "Status of one EvaluationRun: technical/quality/scientific status, completion counts, stages, "
         "warnings.", {"run": {"type": "string", "description": "run id (under the runs root) or run directory"}},
         ("run",), get_run),
    Tool("list_jobs", "Jobs started over MCP (newest first) with state.",
         {"limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20}}, (), list_jobs),
    Tool("get_job", "State of an MCP job (starting, running, cancelling, succeeded, failed, cancelled, lost), log "
         "tail and, once finished, its result (measurement summary, platform result or run status).",
         {"job_id": {"type": "string"}, "tail_lines": {"type": "integer", "minimum": 1, "maximum": 400,
                                                         "default": 30}}, ("job_id",), get_job),
    Tool("set_jetson", "Switches the Jetson of a setup on or off as a job (platform_power_cli set-jetson): 'off' shuts "
         "Linux down gracefully over SSH first, then cuts the rail; 'on' powers it and waits for SSH. Blocked by the "
         "tool while an EvaluationRun holds the platform interlock.",
         {**_SETUP, "state": {"type": "string", "enum": list(_STATES)}}, ("setup_id", "state"), set_jetson,
         controls=True),
    Tool("calibrate_m2_idle", "Measures the M.2 accelerator idle power of a setup as a job (shutdown, M.2 off, boot, "
         "measure; then M.2 on, boot, measure) and saves accelerator_idle_w with its evidence. Needs an SSH-ready "
         "Jetson with the accelerator present; takes several minutes.",
         {**_SETUP, "stabilize_s": {"type": "number", "minimum": 0}, "measure_s": {"type": "number", "minimum": 5}},
         ("setup_id",), calibrate_m2_idle, controls=True),
    Tool("measure_energy", "Energy measurement of a command as a job (energy_measurement_cli measure with this "
         "registry): 'command' runs on this computer for each repeat (use ssh nx@<jetson> '...' for work on the "
         "Jetson); results under <working dir>/EnergyMeasurements/MCP/<setup>/<run_id>. 'runs' is the requested number "
         "of valid repeats; the tool's repeat planning may measure more (it did 3 for runs=1).",
         {**_SETUP, "command": {"type": "string"},
          "duration_s": {"type": "number", "minimum": 1, "maximum": 3600, "description": "expected workload length"},
          "runs": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3},
          "run_id": {"type": "string"},
          "timeout_s": {"type": "number", "minimum": 10, "default": 600}},
         ("setup_id", "command", "duration_s"), measure_energy, controls=True),
    Tool("start_campaign", "Starts an EvaluationRun from a profile as a job (workflow.run_evaluation --profile-driven, "
         "the GUI's start path). Builds follow the profile's build policy; force builds are never requested. "
         "resume=true with run_id continues that run with its archived options. One MCP campaign at a time.",
         {"profile": {"type": "string", "description": "profile id (list_profiles) or YAML path"},
          "run_id": {"type": "string"}, "resume": {"type": "boolean", "default": False},
          "only_model": {"type": "string"}, "models_root": {"type": "string"},
          "require_fresh_run": {"type": "boolean", "default": False},
          "out": {"type": "string", "description": "runs root (default: working dir EvaluationRuns)"}},
         ("profile",), start_campaign, controls=True),
    Tool("cancel_job", "Cancels a running MCP job cooperatively (SIGTERM to the command; runs and measurements clean "
         "up and record the cancellation).", {"job_id": {"type": "string"}}, ("job_id",), cancel_job,
         controls=True),
]
BY_NAME = {t.name: t for t in TOOLS}


def call_tool(ctx: Context, name: str, args: Mapping[str, Any]) -> Any:
    tool = BY_NAME.get(name)
    if tool is None:
        raise ToolError("not_found", f"unknown tool {name!r}")
    args = dict(args or {})
    unknown = sorted(set(args) - set(tool.properties))
    if unknown:
        raise ToolError("bad_request", f"unknown argument(s): {', '.join(unknown)}")
    missing = [k for k in tool.required if args.get(k) in (None, "")]
    if missing:
        raise ToolError("bad_request", f"missing argument(s): {', '.join(missing)}")
    try:
        return tool.handler(ctx, **args)
    except JobError as exc:
        raise ToolError("job", str(exc)) from exc
