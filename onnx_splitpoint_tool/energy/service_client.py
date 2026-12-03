"""Energy measurement through the u.RECS Control service (``energy.backend: service``).

Instead of starting ``urecs-data-collector`` and ``power_calculations`` per repeat, the
tool asks the u.RECS Control service on the controller for a measurement session:

1. ``GET /info`` checks the service and its ``api_version``;
2. a lease on the configured rig keeps other clients from switching the boards;
3. per repeat: ``POST /sessions`` (returns after the pre phase), a ``begin`` marker, the
   same captured workload script the collector would run, an ``end`` marker,
   ``POST /sessions/{id}/stop`` (post phase, evaluation) and the result;
4. the result of the rig's system channel becomes the per-repeat summary
   (``energy_total_j``, ``active_duration_s``, ``avg_power_w``) that the collector path
   gets from ``power_calculations``; idle baselines are applied by the same code.

The service delivers unsubtracted input energy.  With the service's input calibration
(method ``calibrated``) the Full-System current scale of this tool is not applied, the
calibration replaces it; with ``chapter4`` the verified scale is applied as before.

Phase 3 of ``docs/messdienst-design.md`` (uRECSstuff): opt-in per hardware setup, the
collector stays the default.  Results are not claim-eligible until the A/B comparison
against the collector has been documented.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

SUPPORTED_API_VERSIONS = (1,)
SERVICE_BACKEND = "service"
COLLECTOR_BACKEND = "collector"
ENERGY_BACKENDS = (COLLECTOR_BACKEND, SERVICE_BACKEND)
DEFAULT_SERVICE_URL = "http://127.0.0.1:8765"
DEFAULT_CHANNEL = "system"
WINDOW_NAME = "command"
CLIENT_NAME = "onnx-splitpoint-tool"
SERVICE_SUMMARY_SCHEMA = "onnx_splitpoint_tool/energy_service_measurement"


class ServiceError(RuntimeError):
    """An error answer of the service (``code`` as in its REST API) or no answer at all."""

    def __init__(self, code: str, message: str, status: int | None = None, details: Any = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)
        self.status = status
        self.details = details


class ServiceClient:
    """Minimal REST client of u.RECS Control (standard library only)."""

    def __init__(self, url: str = DEFAULT_SERVICE_URL, *, timeout_s: float = 30.0,
                 token: str | None = None, client_name: str = CLIENT_NAME) -> None:
        url = str(url or DEFAULT_SERVICE_URL).strip().rstrip("/")
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"service_url must be http(s)://host:port, got {url!r}")
        if parsed.path.endswith("/api/v1"):
            url = url[: -len("/api/v1")]
        self.url = url
        self.base = url + "/api/v1"
        self.timeout_s = float(timeout_s)
        self.token = token if token is not None else os.environ.get("URECS_CONTROL_TOKEN") or None
        self.client_name = client_name
        self.lease: str | None = None

    # ---------- transport ----------
    def call(self, method: str, path: str, body: Mapping[str, Any] | None = None, *,
             timeout_s: float | None = None) -> dict[str, Any]:
        data = json.dumps(dict(body)).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json", "X-Client": self.client_name}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.lease:
            headers["X-Lease"] = self.lease
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            try:
                err = json.loads(exc.read() or b"{}").get("error") or {}
            except ValueError:
                err = {}
            raise ServiceError(err.get("code") or f"http_{exc.code}", err.get("message") or str(exc),
                               exc.code, err.get("details")) from None
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ServiceError("unreachable", f"u.RECS Control at {self.url} not reachable: {reason}") from None

    # ---------- operations ----------
    def info(self) -> dict[str, Any]:
        info = self.call("GET", "/info")
        version = info.get("api_version")
        if version not in SUPPORTED_API_VERSIONS:
            raise ServiceError("api_version", f"service api_version {version!r} is not supported "
                               f"(supported: {', '.join(map(str, SUPPORTED_API_VERSIONS))})")
        return info

    def rig(self, rig: str) -> dict[str, Any]:
        return self.call("GET", f"/rigs/{urllib.parse.quote(rig, safe='')}")

    def acquire_lease(self, rig: str, owner: str, ttl_s: float = 300.0) -> dict[str, Any]:
        out = self.call("POST", f"/rigs/{urllib.parse.quote(rig, safe='')}/lease",
                        {"owner": owner, "ttl_s": float(ttl_s), **({"lease": self.lease} if self.lease else {})})
        self.lease = out.get("lease") or self.lease
        return out

    def release_lease(self, rig: str) -> None:
        if not self.lease:
            return
        try:
            self.call("DELETE", f"/rigs/{urllib.parse.quote(rig, safe='')}/lease", {"lease": self.lease})
        finally:
            self.lease = None

    def start_session(self, rig: str, *, pre_s: float, post_s: float, max_duration_s: float,
                      label: str = "", client: Mapping[str, Any] | None = None,
                      channels: list[str] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"rig": rig, "pre_s": float(pre_s), "post_s": float(post_s),
                                "max_duration_s": float(max_duration_s), "label": str(label)[:200],
                                "client": dict(client or {})}
        if channels:
            body["channels"] = list(channels)
        # returns after all sources deliver data and the pre phase has run
        return self.call("POST", "/sessions", body, timeout_s=self.timeout_s + float(pre_s) + 30.0)

    def marker(self, session: str, name: str, kind: str, t_client: float | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"name": name, "kind": kind}
        if t_client is not None:
            body["t_client"] = float(t_client)
        return self.call("POST", f"/sessions/{session}/markers", body)

    def stop(self, session: str, post_s: float = 0.0) -> dict[str, Any]:
        return self.call("POST", f"/sessions/{session}/stop", {"wait": True},
                         timeout_s=self.timeout_s + float(post_s) + 60.0)

    def result(self, session: str) -> dict[str, Any]:
        return self.call("GET", f"/sessions/{session}/result")

    def cancel(self, session: str) -> dict[str, Any]:
        return self.call("DELETE", f"/sessions/{session}")

    def session(self, session: str) -> dict[str, Any]:
        return self.call("GET", f"/sessions/{session}")

    def node_power(self, board: str, node: str, action: str, wait_s: float = 0.0) -> dict[str, Any]:
        return self.call("POST", f"/boards/{urllib.parse.quote(board, safe='')}/nodes/{node}/power",
                         {"action": action, "wait_s": float(wait_s)}, timeout_s=self.timeout_s + float(wait_s))

    def m2_power(self, board: str, action: str) -> dict[str, Any]:
        return self.call("POST", f"/boards/{urllib.parse.quote(board, safe='')}/m2/m2/power", {"action": action})


# ---------- power control (power_control behind the client) ----------
def switch_via_service(energy: Mapping[str, Any], kind: str, target: str, *, owner: str = CLIENT_NAME,
                       node_wait_s: float = 15.0, client: ServiceClient | None = None) -> dict[str, Any]:
    """Jetson or upper M.2 slot on/off through u.RECS Control instead of the UDP toggle.

    Unlike the firmware's toggle tokens the service switches to an explicit state and reports
    whether it was reached (a Linux shutdown already cuts the Jetson rail on our firmware; a
    toggle afterwards would switch it on again).
    """
    if kind not in ("jetson", "m2") or target not in ("on", "off"):
        raise ValueError(f"switch_via_service: kind jetson|m2 and target on|off, got {kind!r} {target!r}")
    rig = str(energy.get("rig") or "")
    if not rig:
        raise ServiceError("bad_request", "energy.rig missing for energy.backend service")
    client = client or ServiceClient(str(energy.get("service_url") or DEFAULT_SERVICE_URL))
    client.info()
    rig_info = client.rig(rig)
    boards = list(rig_info.get("boards") or [])
    if len(boards) != 1:
        raise ServiceError("bad_request", f"rig {rig!r} must have exactly one board for power control, has {boards}")
    board = boards[0]
    node = str(rig_info.get("node") or "jetson")
    client.acquire_lease(rig, owner=owner, ttl_s=120.0)
    try:
        if kind == "jetson":
            out = client.node_power(board, node, target, wait_s=node_wait_s)
            reached = out.get("reached")
            if reached is None and isinstance(out.get("result"), Mapping):
                reached = out["result"].get("reached")
        else:
            out = client.m2_power(board, target)
            power = out.get("power") if "power" in out else (out.get("result") or {}).get("power")
            reached = None if power is None else str(power).lower() == target
    finally:
        client.release_lease(rig)
    return {
        "ok": True,
        "local_send_ok": True,
        "command": f"{kind} {target}",
        "sent_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "delivery_evidence": "urecs_control_service_acknowledged",
        "controller_acknowledged": True,
        "physical_state_confirmed": reached is True,
        "service_url": client.url,
        "service_rig": rig,
        "service_board": board,
        "service_response": out,
    }


# ---------- result mapping ----------
def summary_from_service_result(result: Mapping[str, Any], *, channel: str = DEFAULT_CHANNEL,
                                window: str = WINDOW_NAME) -> dict[str, Any]:
    """One window/channel of a service result as the per-repeat summary of the tool.

    Keys follow ``extract_power_calculation_summary`` (``energy_total_j``,
    ``active_duration_s``, ``avg_power_w``) plus the service's quality and method fields.
    """
    windows = [w for w in (result.get("windows") or []) if isinstance(w, Mapping)]
    chosen = next((w for w in windows if w.get("name") == window), None)
    out: dict[str, Any] = {"source": "urecs_control_service", "source_key": f"{window}/{channel}",
                           "energy_total_j": None, "active_duration_s": None, "avg_power_w": None}
    if chosen is None:
        out.update(service_quality="missing_window",
                   service_validation_errors=[f"window {window!r} not in the service result"])
        return out
    ch = (chosen.get("channels") or {}).get(channel)
    if not isinstance(ch, Mapping):
        out.update(service_quality="missing_channel",
                   service_validation_errors=[f"channel {channel!r} not in window {window!r}"])
        return out
    energy, duration, power = (_num(ch.get(k)) for k in ("energy_j", "duration_s", "mean_w"))
    out.update({
        "energy_total_j": energy,
        "active_duration_s": duration,
        "avg_power_w": power if power is not None else (energy / duration if energy is not None and duration else None),
        "service_method": ch.get("method"),
        "service_energy_semantics": ch.get("energy_semantics"),
        "service_calibration": ch.get("calibration"),
        "service_shift_v": ch.get("shift_v"),
        "service_quality": ch.get("quality"),
        "service_valid_for_final_energy": ch.get("valid_for_final_energy") is True,
        "service_validation_errors": list(ch.get("validation_errors") or []),
        "service_sample_count": ch.get("sample_count"),
        "service_dropped_samples": ch.get("dropped_samples"),
        "service_boundary_uncertainty_samples": ch.get("boundary_uncertainty_samples"),
        "service_rate_hz": ch.get("rate_hz"),
        "service_window_t_begin": chosen.get("t_begin"),
        "service_window_t_end": chosen.get("t_end"),
    })
    if isinstance(ch.get("chapter4"), Mapping):             # same samples, old formula, for comparison
        out["service_chapter4_energy_j"] = _num(ch["chapter4"].get("energy_j"))
        out["service_chapter4_avg_power_w"] = _num(ch["chapter4"].get("mean_w"))
    return out


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


# ---------- one repeat ----------
def _run_workload(script: Path, *, timeout_s: float, cancel_event: Any = None,
                  env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Runs the captured workload script (it writes stdout/stderr/timing itself)."""
    started = time.monotonic()
    proc = subprocess.Popen(["bash", str(script)], stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, **dict(env or {})})
    reason = ""
    while True:
        try:
            rc = proc.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            pass
        if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
            reason = "cancelled"
        elif time.monotonic() - started > timeout_s:
            reason = "timeout"
        if reason:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            rc = proc.returncode
            break
    return {"rc": rc, "reason": reason, "elapsed_s": time.monotonic() - started}


def measure_command_once(client: ServiceClient, rig: str, command_script: Path, run_dir: Path, *,
                         pre_s: float, post_s: float, timeout_s: float, label: str,
                         client_info: Mapping[str, Any] | None = None, channel: str = DEFAULT_CHANNEL,
                         cancel_event: Any = None, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """One session around one workload run; writes service_*.json into run_dir."""
    entry: dict[str, Any] = {"energy_backend": SERVICE_BACKEND, "service_url": client.url, "service_rig": rig,
                             "service_channel": channel}
    max_duration = min(86400.0, max(60.0, float(timeout_s) + float(pre_s) + float(post_s) + 60.0))
    session = None
    try:
        started = client.start_session(rig, pre_s=pre_s, post_s=post_s, max_duration_s=max_duration,
                                       label=label, client=client_info)
        session = started.get("session")
        entry["service_session"] = session
        entry["service_session_warnings"] = list(started.get("warnings") or [])
        _write(run_dir / "service_session_start.json", started)
        begin = client.marker(session, WINDOW_NAME, "begin", t_client=time.time())
        workload = _run_workload(command_script, timeout_s=timeout_s, cancel_event=cancel_event, env=env)
        end = client.marker(session, WINDOW_NAME, "end", t_client=time.time())
        entry.update(workload_rc=workload["rc"], workload_stop_reason=workload["reason"],
                     service_marker_begin=begin, service_marker_end=end)
        stopped = client.stop(session, post_s=post_s)
        if stopped.get("state") != "done":
            raise ServiceError("session_" + str(stopped.get("state")),
                               str(stopped.get("error") or "session did not finish"))
        result = stopped.get("result") or client.result(session)
        entry["service_session_folder"] = stopped.get("folder") or ""
        session = None                                  # finished; nothing to cancel
    except BaseException:
        if session:
            try:
                client.cancel(session)
            except ServiceError:
                pass
        raise
    _write(run_dir / "service_result.json", result)
    entry["service_result_path"] = str(run_dir / "service_result.json")
    entry["service_provenance"] = result.get("provenance") or {}
    entry["service_warnings"] = list(result.get("warnings") or [])
    entry["service_baseline"] = result.get("baseline") or {}
    entry.update(summary_from_service_result(result, channel=channel))
    return entry


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


# ---------- whole measurement ----------
UNSUPPORTED_WITH_SERVICE = (
    "calibration_manifest", "calibration_sha256", "preflight_command", "preflight_prepare_command",
    "capture_admission_file", "capture_admission_hook", "_task_budget", "reuse_campaign_repeats",
)


def unsupported_service_options(kwargs: Mapping[str, Any]) -> list[str]:
    """Options of run_fast_firmware_measurement the service backend does not carry yet."""
    bad = [k for k in UNSUPPORTED_WITH_SERVICE if kwargs.get(k) not in (None, "", False)]
    role = str(kwargs.get("host_normalization_role") or "").strip().lower()
    if role not in ("", "none"):
        bad.append("host_normalization_role")
    return bad


def run_service_measurement(
    command: str,
    out_dir: str | Path,
    *,
    setup: Any,
    defaults: Any = None,
    cwd: str | Path | None = None,
    duration_s: float | None = None,
    run_count: int | None = None,
    timeout_s: float | None = None,
    setup_id: str | None = None,
    run_id: str | None = None,
    confidence_level: float | None = None,
    physical_scope: str | None = None,
    cancel_event: Any = None,
    subprocess_env: Mapping[str, str] | None = None,
    client: ServiceClient | None = None,
    **ignored: Any,
) -> dict[str, Any]:
    """The service counterpart of ``run_fast_firmware_measurement`` (same summary keys)."""
    from .collector import (  # local import: collector imports this module lazily
        _repeat_statistics, _runtime_work_unit_evidence, _write_captured_workload_script,
        _read_workload_timing, apply_configured_energy_baselines, write_command_script,
    )
    from .config import EnergyDefaults
    from .full_system_gain import verify_full_system_current_scale_calibration

    defaults = defaults or EnergyDefaults()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_id = setup_id or getattr(setup, "setup_id", "") or ""
    run_count = max(1, int(run_count if run_count is not None else getattr(defaults, "run_count", 1)))
    confidence_level = min(0.999, max(0.50, float(
        confidence_level if confidence_level is not None else getattr(defaults, "confidence_level", 0.95))))
    physical_scope = str(physical_scope or getattr(defaults, "physical_scope", "FS") or "FS").strip().upper()
    pre_s = float(getattr(defaults, "pre_duration_s", 5.0))
    post_s = float(getattr(defaults, "post_duration_s", 5.0))
    rig = str(getattr(setup, "service_rig", "") or "")
    url = str(getattr(setup, "service_url", "") or DEFAULT_SERVICE_URL)
    workload_budget = float(duration_s) if duration_s else float(getattr(defaults, "measurement_duration_s", 60.0))
    workload_timeout = float(timeout_s) if timeout_s is not None else workload_budget + float(
        getattr(defaults, "command_startup_budget_s", 15.0)) + 120.0
    base: dict[str, Any] = {
        "schema": SERVICE_SUMMARY_SCHEMA, "schema_version": 1, "energy_backend": SERVICE_BACKEND,
        "service_url": url, "service_rig": rig, "setup_id": setup_id, "run_id": run_id or "",
        "out_dir": str(out_dir), "command": command, "run_count": run_count,
        "energy_physical_scope": physical_scope, "confidence_level": confidence_level,
        # Phase 3: opt-in and not yet compared against the collector (A/B, 1 %).
        "scientific_primary_claim_eligible": False,
        "claim_exclusion_reason": "energy_backend_service_pending_ab_validation",
    }
    if not rig:
        return _finish(out_dir, {**base, "ok": False, "status": "service_rig_missing",
                                 "error": "energy.rig (u.RECS Control rig) missing for this setup", "runs": []})

    client = client or ServiceClient(url)
    try:
        info = client.info()
        rig_info = client.rig(rig)
        client.acquire_lease(rig, owner=f"{CLIENT_NAME}:{setup_id or 'energy'}",
                             ttl_s=max(300.0, workload_timeout + pre_s + post_s + 120.0))
    except ServiceError as exc:
        return _finish(out_dir, {**base, "ok": False, "status": f"service_{exc.code}", "error": exc.message,
                                 "runs": []})
    base["service_info"] = {k: info.get(k) for k in ("api_version", "name", "version", "git", "config")}
    base["service_rig_config"] = rig_info.get("config") or {k: rig_info.get(k) for k in ("boards", "channels")}

    scale_verification = verify_full_system_current_scale_calibration(setup, physical_scope=physical_scope)
    runs: list[dict[str, Any]] = []
    cancelled = False
    try:
        for i in range(run_count):
            if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
                cancelled = True
                break
            run_dir = out_dir / f"run_{i:03d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            workload_script = write_command_script(run_dir / "workload_command.sh", command, cwd=cwd)
            command_script = _write_captured_workload_script(
                run_dir / "energy_command.sh", workload_script,
                stdout_path=run_dir / "workload_stdout.log", stderr_path=run_dir / "workload_stderr.log",
                timing_path=run_dir / "workload_timing.txt")
            entry: dict[str, Any] = {"run_index": i, "run_dir": str(run_dir)}
            try:
                client.acquire_lease(rig, owner=f"{CLIENT_NAME}:{setup_id or 'energy'}",
                                     ttl_s=max(300.0, workload_timeout + pre_s + post_s + 120.0))   # renew
                entry.update(measure_command_once(
                    client, rig, command_script, run_dir, pre_s=pre_s, post_s=post_s,
                    timeout_s=workload_timeout, label=f"{setup_id}:{run_id or out_dir.name}:repeat:{i:03d}",
                    client_info={"tool": CLIENT_NAME, "setup_id": setup_id, "run_id": run_id or "",
                                 "repeat": i},
                    cancel_event=cancel_event, env=subprocess_env))
            except ServiceError as exc:
                entry.update(postprocess_status="failed", service_error=f"{exc.code}: {exc.message}")
                runs.append(entry)
                _write(run_dir / "service_entry.json", entry)
                if exc.code in ("unreachable", "api_version", "lease_held", "not_found"):
                    break
                continue
            entry["workload_timing"] = _read_workload_timing(run_dir / "workload_timing.txt")
            work = _runtime_work_unit_evidence(run_dir)
            entry["runtime_work_units"] = work.get("count")
            entry["runtime_work_unit_evidence"] = work
            entry.update(_apply_baselines(entry, setup, physical_scope, scale_verification,
                                          apply_configured_energy_baselines, verify_full_system_current_scale_calibration))
            ok = (entry.get("energy_total_j") is not None and entry.get("service_valid_for_final_energy")
                  and entry.get("workload_rc") == 0 and not entry.get("workload_stop_reason"))
            entry["postprocess_status"] = "ok" if ok else "failed"
            if ok and entry.get("runtime_work_units"):
                entry["energy_per_work_unit_j"] = float(entry["energy_total_j"]) / int(entry["runtime_work_units"])
            if entry.get("workload_stop_reason") == "cancelled":
                cancelled = True
            runs.append(entry)
            _write(run_dir / "service_entry.json", entry)
            if cancelled:
                break
    finally:
        try:
            client.release_lease(rig)
        except ServiceError:
            pass

    valid = [r for r in runs if r.get("postprocess_status") == "ok"]

    def stats(key: str) -> dict[str, Any]:
        return _repeat_statistics([r[key] for r in valid if _num(r.get(key)) is not None], confidence_level)

    energy, power, dyn, per_work = (stats(k) for k in
                                    ("energy_total_j", "avg_power_w", "energy_dynamic_j", "energy_per_work_unit_j"))
    chapter4 = stats("service_chapter4_energy_j")
    ok = bool(valid) and len(valid) == run_count and not cancelled
    methods = sorted({str(r.get("service_method")) for r in valid if r.get("service_method")})
    calibrations = sorted({str(r.get("service_calibration")) for r in valid if r.get("service_calibration")})
    summary = {
        **base,
        "ok": ok,
        "status": "cancelled" if cancelled else "ok" if ok else "partial" if valid else "failed",
        "cancelled": cancelled,
        "runs": runs,
        "valid_postprocessed_runs": len(valid),
        "requested_valid_repeat_count": run_count,
        "repeat_contract_complete": len(valid) == run_count,
        "avg_energy_total_j": energy.get("mean"),
        "energy_total_j_sample_stddev": energy.get("sample_stddev"),
        "energy_total_j_ci_low": energy.get("ci_low"),
        "energy_total_j_ci_high": energy.get("ci_high"),
        "avg_power_w": power.get("mean"),
        "avg_power_w_sample_stddev": power.get("sample_stddev"),
        "avg_energy_dynamic_j": dyn.get("mean"),
        "avg_energy_per_work_unit_j": per_work.get("mean"),
        "energy_statistics": {"energy_j": energy, "avg_power_w": power, "energy_dynamic_j": dyn,
                              "energy_per_work_unit_j": per_work},
        "service_methods": methods,
        "service_calibrations": calibrations,
        "service_chapter4_energy_total_j": chapter4.get("mean"),
        "service_sessions": [r.get("service_session") for r in runs if r.get("service_session")],
        "provenance": {
            "energy_backend": SERVICE_BACKEND,
            "service": base["service_info"],
            "rig": rig,
            "sessions": [{"session": r.get("service_session"), "folder": r.get("service_session_folder"),
                          "provenance": r.get("service_provenance")} for r in runs if r.get("service_session")],
            "calibrations": calibrations,
        },
        "full_system_current_scale_verification": scale_verification,
        "energy_calibrated_input_unsubtracted": bool(valid) and all(
            r.get("service_method") == "calibrated" for r in valid),
    }
    if not ok and not cancelled:
        failed = [r for r in runs if r.get("postprocess_status") != "ok"]
        summary["error"] = "; ".join(_failure_text(r) for r in failed[:3]) or "no valid repeats"
    return _finish(out_dir, summary)


def _apply_baselines(entry: Mapping[str, Any], setup: Any, physical_scope: str, scale_verification: Mapping[str, Any],
                     apply_configured_energy_baselines: Any, verify: Any) -> dict[str, Any]:
    norm = {k: entry.get(k) for k in ("energy_total_j", "active_duration_s", "avg_power_w")}
    calibrated = entry.get("service_method") == "calibrated"
    # The service calibration covers the whole input chain; the tool's FS current scale must not apply on top.
    verification = verify({}, physical_scope=physical_scope) if calibrated else dict(scale_verification)
    out = apply_configured_energy_baselines(
        norm, idle_baseline_w=getattr(setup, "idle_baseline_w", None), accelerator_idle_w=None,
        physical_scope=physical_scope, full_system_current_scale_verification=verification,
        setup_id=getattr(setup, "setup_id", ""), accelerator=getattr(setup, "accelerator", ""))
    if calibrated:
        out["full_system_current_scale_status"] = "replaced_by_service_calibration"
    return out


def _failure_text(entry: Mapping[str, Any]) -> str:
    if entry.get("service_error"):
        return f"repeat {entry.get('run_index')}: {entry['service_error']}"
    if entry.get("workload_stop_reason"):
        return f"repeat {entry.get('run_index')}: workload {entry['workload_stop_reason']}"
    if entry.get("workload_rc") not in (0, None):
        return f"repeat {entry.get('run_index')}: workload rc={entry['workload_rc']}"
    errs = entry.get("service_validation_errors") or []
    return f"repeat {entry.get('run_index')}: {entry.get('service_quality')}" + (f" ({'; '.join(errs)})" if errs else "")


def _finish(out_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    _write(out_dir / "energy_summary.json", summary)
    _write(out_dir / "energy_aggregate.json", summary)
    return summary


def describe_backend(setup: Any) -> str:
    backend = getattr(setup, "energy_backend", COLLECTOR_BACKEND) or COLLECTOR_BACKEND
    if backend != SERVICE_BACKEND:
        return backend
    return f"service {getattr(setup, 'service_url', '') or DEFAULT_SERVICE_URL} rig {getattr(setup, 'service_rig', '')}"


__all__ = [
    "COLLECTOR_BACKEND", "DEFAULT_SERVICE_URL", "ENERGY_BACKENDS", "SERVICE_BACKEND", "ServiceClient",
    "ServiceError", "describe_backend", "measure_command_once", "run_service_measurement",
    "summary_from_service_result", "switch_via_service", "unsupported_service_options",
]
