"""u.RECS Control as the energy acquisition backend: service collector, calibrated energy,
setup fields, power control.

The stub answers like u.RECS Control's REST API v1, so most tests need neither the service
nor hardware. The tests at the end run the real service with its fake board (package
``urecs_control``) and, for the whole chain, the native ``power_calculations``; they are
skipped where those are not installed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from onnx_splitpoint_tool.energy import service_client as sc
from onnx_splitpoint_tool.energy.collector import run_fast_firmware_measurement
from onnx_splitpoint_tool.energy.config import (
    EnergyDefaults,
    EnergySetup,
    energy_setup_from_raw,
    setup_from_mapping,
)

SHIM = sc.SERVICE_COLLECTOR_PATH


def _shim_alias(tmp_path):
    """The shim under a name the controller's process probe does not flag.

    Parallel tests (test_generic_completion_dispatch) treat a running
    'urecs-data-collector' process as competing work."""
    alias = tmp_path / "service-collector-under-test"
    if not alias.exists():
        alias.symlink_to(SHIM)
    return alias


def channel(method="chapter4", energy=12.0, duration=1.0, quality="ok"):
    out = {"method": method, "energy_j": energy, "duration_s": duration, "mean_w": energy / duration,
           "quality": quality, "valid_for_final_energy": quality == "ok", "validation_errors": [],
           "rate_hz": 2000, "first_sample_index": 10000, "last_sample_index": 12000, "total_samples": 30000,
           "sample_count": 2001, "dropped_samples": 0, "duplicate_count": 0, "reorder_count": 0,
           "boundary_uncertainty_samples": 64, "start_boundary_uncertainty_samples": 64,
           "end_boundary_uncertainty_samples": 64, "trace_covers_window": True}
    if method == "calibrated":
        out.update(calibration="cal-urecs1-1", shift_v=0.01,
                   chapter4={"energy_j": energy * 1.1, "mean_w": energy * 1.1 / duration})
    return out


class Stub:
    """u.RECS Control REST v1, just enough for the client."""

    def __init__(self, api_version=1, method="chapter4", quality="ok"):
        self.api_version, self.method, self.quality = api_version, method, quality
        self.calls: list[tuple[str, str, dict, dict]] = []
        self.lease_holder = None
        self.markers: list[str] = []
        self.switched: list[tuple[str, str]] = []
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body, raw=None):
                raw = raw if raw is not None else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self, method):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else {}
                stub.calls.append((method, self.path, body, dict(self.headers)))
                if "/data?" in self.path:
                    return self._send(200, None, b"PAR1-fake-trace")
                status, out = stub.route(method, self.path, body, self.headers)
                self._send(status, out)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

            def do_DELETE(self):
                self._handle("DELETE")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def route(self, method, path, body, headers):
        p = path.removeprefix("/api/v1")
        rig = {"boards": ["urecs1"], "node": "jetson", "lease": None,
               "channels": {"system": {"source": "urecs1.fast", "signal": "input_current", "rate": 2000}}}
        if p == "/info":
            return 200, {"api_version": self.api_version, "name": "urecs-control", "version": "0.test",
                         "git": "abc1234", "config": {"sha256": "f" * 64}}
        if p == "/boards":
            return 200, {"urecs1": {"address": "192.168.0.197"}}
        if p == "/rigs":
            return 200, {"orin_nx_01": rig}
        if p == "/rigs/orin_nx_01":
            return 200, rig
        if p.startswith("/rigs/") and p.endswith("/lease"):
            if method == "POST":
                if self.lease_holder and body.get("lease") != self.lease_holder:
                    return 409, {"error": {"code": "lease_held", "message": "rig leased by someone"}}
                self.lease_holder = "L1"
                return 200, {"lease": "L1"}
            self.lease_holder = None
            return 200, {"released": True}
        if headers.get("X-Lease") != self.lease_holder and method == "POST" and not p.endswith("/stop"):
            return 409, {"error": {"code": "lease_held", "message": "no lease"}}
        if p == "/boards/urecs1/nodes/jetson/power":
            self.switched.append(("jetson", body["action"]))
            return 200, {"node": "jetson", "action": body["action"], "power": body["action"], "reached": True}
        if p == "/boards/urecs1/m2/m2/power":
            self.switched.append(("m2", body["action"]))
            return 200, {"power": body["action"], "mode": "forced", "via": "shell"}
        if p == "/sessions" and method == "POST":
            self.markers = []
            return 200, {"session": "s-1", "state": "pre", "warnings": []}
        if p == "/sessions/s-1/markers":
            self.markers.append(f"{body['name']}:{body['kind']}")
            return 200, {"session": "s-1", "name": body["name"], "kind": body["kind"], "t": 1.0}
        if p == "/sessions/s-1/stop":
            result = {"session": "s-1",
                      "windows": [{"name": "command", "channels": {"system": channel(self.method,
                                                                                    quality=self.quality)}}],
                      "provenance": {"service": {"git": "abc1234"}}, "warnings": []}
            return 200, {"session": "s-1", "state": "done", "folder": "/x/s-1", "result": result}
        if p == "/sessions/s-1" and method == "DELETE":
            return 200, {"session": "s-1", "deleted": True}
        return 404, {"error": {"code": "not_found", "message": p}}


@pytest.fixture
def stub(monkeypatch):
    s = Stub()
    monkeypatch.setenv(sc.SERVICE_URL_ENV, s.url)
    yield s
    s.close()


def collector_args(tmp_path, command):
    return [f"-s={tmp_path / 'storage'}", "-d=2s", "-b=0s", "-e=0s", f"-c={command}", "--run-id", "run1",
            "--window-id", "run1:repeat:000", "fast-firmware", "--address=192.168.0.197", "--data-port=3000",
            "--channel=0", "--sample-rate=2000"]


def script(tmp_path, body):
    path = tmp_path / "energy_command.sh"
    path.write_text("#!/usr/bin/env bash\n" + body + "\n")
    path.chmod(0o755)
    return path


# ---------- configuration ----------
def test_setup_fields_from_registry():
    raw = {"id": "orin_hailo8", "energy": {"enabled": True, "urecs_address": "192.168.0.197",
                                           "backend": "service", "service_url": "http://127.0.0.1:8765",
                                           "rig": "orin_nx_01", "service_calibration": "cal-1",
                                           "service_calibration_sha256": "A" * 64}}
    setup = energy_setup_from_raw(raw)
    assert (setup.service_calibration, setup.service_calibration_sha256) == ("cal-1", "a" * 64)
    assert (setup.energy_backend, setup.service_url, setup.service_rig) == (
        "service", "http://127.0.0.1:8765", "orin_nx_01")
    assert setup.registry_contract_valid, setup.registry_contract_errors
    again = setup_from_mapping({"setup_id": "orin_hailo8", **setup.to_dict()})
    assert (again.energy_backend, again.service_url, again.service_rig) == ("service", "http://127.0.0.1:8765",
                                                                            "orin_nx_01")
    assert again.service_calibration_sha256 == "a" * 64


def test_collector_default_keeps_serialization():
    setup = energy_setup_from_raw({"id": "a", "energy": {"enabled": True, "urecs_address": "192.168.0.197"}})
    assert setup.energy_backend == "collector"
    assert not {"energy_backend", "service_url", "service_rig", "service_calibration",
                "service_calibration_sha256"} & set(setup.to_dict())


@pytest.mark.parametrize("energy, error", [
    ({"backend": "magic"}, "setup_energy_backend_invalid"),
    ({"backend": "service", "rig": "r", "service_url": "ftp://x"}, "setup_energy_service_url_invalid"),
    ({"backend": "service", "service_calibration": "cal-1"}, "setup_service_calibration_needs_id_and_sha256"),
    ({"backend": "service", "service_calibration": "c", "service_calibration_sha256": "xyz"},
     "setup_service_calibration_sha256_invalid"),
])
def test_setup_field_errors(energy, error):
    setup = energy_setup_from_raw({"id": "a", "energy": {"enabled": True, "urecs_address": "192.168.0.197",
                                                         **energy}})
    assert error in setup.registry_contract_errors


def test_service_backend_needs_the_service_collector(tmp_path):
    setup = EnergySetup(setup_id="a", urecs_address="192.168.0.197", energy_backend="service")
    with pytest.raises(ValueError, match="service collector"):
        run_fast_firmware_measurement("true", tmp_path / "m", setup=setup, defaults=EnergyDefaults(),
                                      run_count=1, duration_s=1.0)
    assert sc.is_service_collector(SHIM) and not sc.is_service_collector(__file__)
    assert os.access(SHIM, os.X_OK)


# ---------- client ----------
def test_api_version_is_checked():
    s = Stub(api_version=2)
    try:
        with pytest.raises(sc.ServiceError) as e:
            sc.ServiceClient(s.url).info()
        assert e.value.code == "api_version"
    finally:
        s.close()


def test_unreachable_service():
    with pytest.raises(sc.ServiceError) as e:
        sc.ServiceClient("http://127.0.0.1:9", timeout_s=2).info()
    assert e.value.code == "unreachable"


def test_summary_mapping():
    res = {"windows": [{"name": "command", "channels": {"system": channel("calibrated", 30.0, 2.0)}}]}
    out = sc.summary_from_service_result(res)
    assert out["energy_total_j"] == 30.0 and out["active_duration_s"] == 2.0 and out["avg_power_w"] == 15.0
    assert out["service_method"] == "calibrated" and out["service_calibration"] == "cal-urecs1-1"
    assert out["service_chapter4_energy_j"] == pytest.approx(33.0)
    assert sc.summary_from_service_result({"windows": []})["service_quality"] == "missing_window"


# ---------- service collector (the urecs-data-collector command line) ----------
def test_service_collector_writes_collector_evidence(stub, tmp_path):
    cmd = script(tmp_path, "echo work; exit 0")
    rc = sc.capture_main(collector_args(tmp_path, cmd))
    assert rc == 0
    storage = tmp_path / "storage"
    marker = json.loads((storage / "command_window_markers.json").read_text())
    assert marker["schema"] == "urecs-data-collector/command-window-markers" and marker["schema_version"] == 2
    assert (marker["run_id"], marker["window_id"]) == ("run1", "run1:repeat:000")
    assert marker["command"]["argv"] == [str(cmd)] and marker["command"]["process_rc"] == 0
    assert marker["command"]["start_realtime_ns"] < marker["command"]["end_realtime_ns"]
    s = marker["stream"]
    assert (s["first_sample_index"], s["last_sample_index"], s["total_samples"]) == (10000, 12000, 30000)
    assert s["trace_path"] == "fast_firmware.parquet" and marker["valid_for_final_energy"] is True
    assert (storage / "fast_firmware.parquet").read_bytes() == b"PAR1-fake-trace"
    assert json.loads((storage / sc.SERVICE_RESULT_FILE).read_text())["session"] == "s-1"
    assert stub.markers == ["command:begin", "command:end"] and stub.lease_holder is None


def test_service_collector_executable(stub, tmp_path):
    cmd = script(tmp_path, "exit 4")
    p = subprocess.run([str(_shim_alias(tmp_path)), *collector_args(tmp_path, cmd)], capture_output=True, text=True, timeout=60,
                       env={**os.environ, sc.SERVICE_URL_ENV: stub.url})
    assert p.returncode == 0, p.stderr                    # acquisition fine, the command's rc is evidence
    marker = json.loads((tmp_path / "storage" / "command_window_markers.json").read_text())
    assert marker["command"]["process_rc"] == 4
    assert "Running command" in p.stdout


def test_service_collector_lease_held(stub, tmp_path):
    stub.lease_holder = "other"
    assert sc.capture_main(collector_args(tmp_path, script(tmp_path, "true"))) == 3


def test_service_collector_rejects_other_rate(stub, tmp_path):
    args = [a if not a.startswith("--sample-rate") else "--sample-rate=1000"
            for a in collector_args(tmp_path, script(tmp_path, "true"))]
    assert sc.capture_main(args) == 3


# ---------- calibrated energy after power_calculations ----------
def write_result(storage, method, energy=10.0):
    storage.mkdir(parents=True, exist_ok=True)
    result = {"session": "s-9", "provenance": {"service": {"git": "abc"}},
              "windows": [{"name": "command", "channels": {"system": channel(method, energy, 2.0)}}]}
    (storage / sc.SERVICE_RESULT_FILE).write_text(json.dumps(result))


def test_calibrated_energy_replaces_chapter4(tmp_path):
    write_result(tmp_path, "calibrated", energy=10.0)                # service: chapter4 = 11.0 on the same samples
    out, applied = sc.apply_service_calibration({"energy_total_j": 11.0, "active_duration_s": 2.0,
                                                 "avg_power_w": 5.5, "max_frame_energy_j": 1.0}, tmp_path)
    assert applied and out["energy_total_j"] == 10.0 and out["avg_power_w"] == 5.0
    assert out["power_calculations_chapter4_energy_total_j"] == 11.0
    assert out["service_calibration"] == "cal-urecs1-1" and "max_frame_energy_j" not in out


def test_calibration_needs_agreeing_chapter4(tmp_path):
    write_result(tmp_path, "calibrated", energy=10.0)
    out, applied = sc.apply_service_calibration({"energy_total_j": 12.0, "active_duration_s": 2.0}, tmp_path)
    assert not applied and out["energy_total_j"] == 12.0
    assert out["service_calibration_status"] == "rejected_chapter4_mismatch_or_invalid"


def test_uncalibrated_or_native_storage_is_unchanged(tmp_path):
    write_result(tmp_path, "chapter4")
    out, applied = sc.apply_service_calibration({"energy_total_j": 12.0}, tmp_path)
    assert not applied and out["service_calibration_status"] == "not_calibrated"
    out, applied = sc.apply_service_calibration({"energy_total_j": 12.0}, tmp_path / "native")
    assert not applied and out == {"energy_total_j": 12.0}


# ---------- power control behind the client ----------
def test_switch_via_service(stub):
    energy = {"backend": "service", "service_url": stub.url, "rig": "orin_nx_01"}
    out = sc.switch_via_service(energy, "jetson", "off")
    assert out["controller_acknowledged"] and out["physical_state_confirmed"]
    out = sc.switch_via_service({"backend": "service", "urecs_address": "192.168.0.197"}, "m2", "on")
    assert out["physical_state_confirmed"] and out["service_rig"] == "orin_nx_01"
    assert stub.switched == [("jetson", "off"), ("m2", "on")]
    assert stub.lease_holder is None


def test_platform_toggle_uses_the_service(stub):
    from onnx_splitpoint_tool import platform_power as pp
    cfg = {"energy": {"backend": "service", "service_url": stub.url, "rig": "orin_nx_01"}, "power_control": {}}
    out = pp._send_configured_toggle({}, cfg, "jetson", target="off")
    assert out["delivery_evidence"] == "urecs_control_service_acknowledged"
    assert stub.switched == [("jetson", "off")]
    with pytest.raises(pp.PlatformConfigurationError):
        pp._send_configured_toggle({}, cfg, "m2")                       # no target: refused, never a toggle
    stub.lease_holder = "other"
    with pytest.raises(pp.PlatformPowerError, match="lease"):
        pp._send_configured_toggle({}, cfg, "m2", target="on")


# ---------- the real service with its fake board ----------
@pytest.fixture
def fake_service(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("urecs_control")
    from urecs_control.api.server import ApiServer
    from urecs_control.cli import add_fake
    from urecs_control.core.config import Config
    from urecs_control.core.service import Service

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "rigs.yaml").write_text(
        "schema: urecs-control/rigs\nschema_version: 1\nboards:\n  fake: {address: 127.0.0.1, connect: none}\n"
        "rigs:\n  orin_nx_01:\n    board: fake\n    channels:\n"
        "      system: {source: fake.fast, signal: input_current, rate: 2000}\n")
    svc = Service(Config(str(tmp_path / "rigs.yaml")).load())
    b = add_fake(svc)
    srv = ApiServer(svc, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{srv.port}"
    monkeypatch.setenv(sc.SERVICE_URL_ENV, url)
    yield url, b.fake[0], svc
    srv.stop()
    svc.close(close_links=True)


def test_power_control_against_urecs_control_fake(fake_service):
    url, _, _ = fake_service
    energy = {"backend": "service", "service_url": url, "urecs_address": "127.0.0.1"}
    switched = [sc.switch_via_service(energy, "jetson", t, node_wait_s=5) for t in ("on", "off")]
    assert [x["physical_state_confirmed"] for x in switched] == [True, True]


def _powercalc():
    powercalc = shutil.which("power_calculations") or str(Path.home() / ".cargo/bin/power_calculations")
    if not os.access(powercalc, os.X_OK):
        pytest.skip("power_calculations not installed")
    return powercalc


def _chain(url, fb, tmp_path, **setup_fields):
    fb.load_a = 1.0
    setup = EnergySetup(setup_id="orin_nx_hailo8_01", enabled=True, urecs_address="127.0.0.1",
                        energy_backend="service", service_url=url, service_rig="orin_nx_01",
                        **setup_fields)
    defaults = EnergyDefaults(collector_binary=str(_shim_alias(tmp_path)), power_calculations_binary=_powercalc(),
                              pre_duration_s=1.0, post_duration_s=1.0)
    try:
        return run_fast_firmware_measurement("sleep 2", tmp_path / "m", setup=setup, defaults=defaults,
                                             run_count=2, duration_s=2.0, setup_id="orin_nx_hailo8_01",
                                             run_id="fake", require_command_window_alignment=True,
                                             exact_run_count=True, diagnostic_only=True,
                                             claim_exclusion_reason="service_chain_test")
    finally:
        fb.load_a = 0.0


def _why(out):
    return json.dumps({k: out.get(k) for k in ("status", "error", "acquisition_integrity_failure_reasons",
                                               "final_energy_gate_failures")}, default=str)


def test_whole_chain_against_urecs_control_fake(fake_service, tmp_path):
    """Tool chain unchanged (binding v2, power_calculations, shadow comparison) over the service.

    Without a service calibration the FS gate is the tool's own and fails here, since this
    setup has no verified FS current scale."""
    url, fb, _ = fake_service
    out = _chain(url, fb, tmp_path)
    runs = out["runs"]
    assert out["energy_backend"] == "service" and len(out["service_sessions"]) == 2
    assert all(r["scientific_primary_energy_status"] == "available" for r in runs), runs[0]
    assert all(r["postprocess_status"] == "ok" and r["service_calibration_status"] == "not_calibrated" for r in runs)
    assert all(r["full_system_scope_calibration_status"] not in ("pass", "pass_service_calibration") for r in runs)
    assert not out["ok"]                               # no aggregate energy without a passed gate
    assert all(1.9 < r["energy_total_j"] / r["avg_power_w"] < 2.4 for r in runs)
    assert all(r["avg_power_w"] > 10 for r in runs)    # 1 A load on ~19 V


def _calibrate(svc, fb):
    from urecs_control.core import calibration as cal_mod
    cid = svc.calibrations.start("fake", label="test")["calibration"]
    for step in cal_mod.STEPS:
        fb.load_a = step["load_a"]
        svc.calibrations.add_point(cid, fb.input_current(), fb.input_voltage())
    fb.load_a = 0.0
    return svc.calibrations.finish(cid, save=True, rig="orin_nx_01")


def test_whole_chain_with_service_calibration(fake_service, tmp_path, monkeypatch):
    from urecs_control.core import calibration as cal_mod
    monkeypatch.setattr(cal_mod, "HWMON_READINGS", 2)
    monkeypatch.setattr(cal_mod, "HWMON_INTERVAL_S", 0.05)
    monkeypatch.setattr(cal_mod, "FAST_S", 0.5)
    url, fb, svc = fake_service
    doc = _calibrate(svc, fb)
    fb.load_a = 1.0
    truth = fb.input_current() * fb.input_voltage()

    out = _chain(url, fb, tmp_path / "pinned", service_calibration=doc["calibration"],
                 service_calibration_sha256=doc["sha256"])
    runs = out["runs"]
    assert out["ok"], _why(out)
    assert all(r["service_calibration_status"] == "applied" for r in runs), runs[0].get("service_calibration_status")
    assert all(r["full_system_scope_calibration_status"] == "pass_service_calibration" for r in runs)
    assert all(r["full_system_current_scale_status"] == "replaced_by_service_calibration" for r in runs)
    assert out["full_system_scope_calibration_status"] == "pass_service_calibration"
    assert out["service_calibrations"] == [doc["calibration"]]
    assert out["avg_power_w"] == pytest.approx(truth, rel=5e-3)
    assert all(r["power_calculations_chapter4_avg_power_w"] > truth * 1.05 for r in runs)  # old chain, same samples

    from onnx_splitpoint_tool.native_energy_reporting import _calibration_fields
    manifest, digest, verified, status = _calibration_fields(
        {**out, "energy_physical_scope": "FS"}, {})
    assert verified and status == "verified_service_calibration" and digest == doc["sha256"]

    other = _chain(url, fb, tmp_path / "unpinned")                    # calibrated, but not pinned in the setup
    assert not other["ok"]
    assert all(r["full_system_scope_calibration_status"] == "service_calibration_not_pinned_in_setup"
               for r in other["runs"])
    wrong = _chain(url, fb, tmp_path / "wrong", service_calibration=doc["calibration"],
                   service_calibration_sha256="0" * 64)
    assert not wrong["ok"]
    assert all(r["full_system_scope_calibration_status"] == "service_calibration_differs_from_pinned"
               for r in wrong["runs"])


def test_environment_check_covers_the_service(stub):
    from onnx_splitpoint_tool.energy.collector import check_energy_environment
    setup = EnergySetup(setup_id="x", enabled=True, urecs_address="192.168.0.197", energy_backend="service",
                        service_url=stub.url)
    out = check_energy_environment(EnergyDefaults(collector_binary=str(SHIM)), setup)
    assert out["service_ok"] and out["service_rig"] == "orin_nx_01", out
    out = check_energy_environment(EnergyDefaults(collector_binary="/bin/true"), setup)
    assert not out["ok"] and not out["service_collector_configured"]
