"""energy.backend: service (u.RECS Control) -- client, result mapping, setup fields, dispatch.

The stub below answers like u.RECS Control's REST API v1, so these tests need neither the
service nor hardware. ``test_against_urecs_control_fake`` runs the real service with its
fake board when the package ``urecs_control`` is installed.
"""
from __future__ import annotations

import json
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


def channel(method="calibrated", energy=12.0, duration=1.0, quality="ok"):
    out = {"method": method, "energy_j": energy, "duration_s": duration, "mean_w": energy / duration,
           "quality": quality, "valid_for_final_energy": quality == "ok", "validation_errors": [],
           "sample_count": 2001, "dropped_samples": 0, "boundary_uncertainty_samples": 1, "rate_hz": 2000,
           "energy_semantics": "service_calibrated_input_energy_unsubtracted"}
    if method == "calibrated":
        out.update(calibration="cal-urecs1-1", shift_v=0.01,
                   chapter4={"energy_j": energy * 1.1, "mean_w": energy * 1.1 / duration})
    return out


class Stub:
    """u.RECS Control REST v1, just enough for one client."""

    def __init__(self, api_version=1, energy=12.0, method="calibrated", quality="ok"):
        self.api_version, self.energy, self.method, self.quality = api_version, energy, method, quality
        self.calls: list[tuple[str, str, dict, dict]] = []
        self.lease_holder = None
        self.markers: list[str] = []
        self.switched: list[tuple[str, str]] = []
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self, method):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else {}
                stub.calls.append((method, self.path, body, dict(self.headers)))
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
        if p == "/info":
            return 200, {"api_version": self.api_version, "name": "urecs-control", "version": "0.test",
                         "git": "abc1234", "config": {"sha256": "f" * 64}}
        if p == "/rigs/orin_nx_01":
            return 200, {"boards": ["urecs1"], "node": "jetson", "channels": {"system": {}}, "lease": None}
        if p == "/boards/urecs1/nodes/jetson/power":
            if headers.get("X-Lease") != self.lease_holder:
                return 409, {"error": {"code": "lease_held", "message": "no lease"}}
            self.switched.append(("jetson", body["action"]))
            return 200, {"board": "urecs1", "node": "jetson", "action": body["action"],
                         "power": body["action"], "reached": True}
        if p == "/boards/urecs1/m2/m2/power":
            self.switched.append(("m2", body["action"]))
            return 200, {"board": "urecs1", "power": body["action"], "mode": "forced", "via": "shell"}
        if p.startswith("/rigs/") and p.endswith("/lease"):
            if method == "POST":
                if self.lease_holder and body.get("lease") != self.lease_holder:
                    return 409, {"error": {"code": "lease_held", "message": "rig leased by someone"}}
                self.lease_holder = "L1"
                return 200, {"lease": "L1"}
            self.lease_holder = None
            return 200, {"released": True}
        if p == "/sessions" and method == "POST":
            if headers.get("X-Lease") != self.lease_holder:
                return 409, {"error": {"code": "lease_held", "message": "no lease"}}
            self.markers = []
            return 200, {"session": "s-1", "state": "pre", "warnings": []}
        if p == "/sessions/s-1/markers":
            self.markers.append(f"{body['name']}:{body['kind']}")
            return 200, {"session": "s-1", "name": body["name"], "kind": body["kind"], "t": 1.0}
        if p == "/sessions/s-1/stop":
            result = {"windows": [{"name": "command", "t_begin": 1.0, "t_end": 2.0,
                                   "channels": {"system": channel(self.method, self.energy, quality=self.quality)}}],
                      "provenance": {"service": {"git": "abc1234"}, "calibrations": {"system": {}}},
                      "warnings": [], "baseline": {}}
            return 200, {"session": "s-1", "state": "done", "folder": "/x/s-1", "result": result}
        if p == "/sessions/s-1" and method == "DELETE":
            return 200, {"session": "s-1", "deleted": True}
        return 404, {"error": {"code": "not_found", "message": p}}


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def service_setup(url, **kw):
    return EnergySetup(setup_id="orin_hailo8", energy_backend="service", service_url=url,
                       service_rig="orin_nx_01", **kw)


def defaults():
    return EnergyDefaults(pre_duration_s=0.0, post_duration_s=0.0)


# ---------- configuration ----------
def test_setup_fields_from_registry():
    raw = {"id": "orin_hailo8", "energy": {"enabled": True, "urecs_address": "192.168.0.197",
                                           "backend": "service", "service_url": "http://127.0.0.1:8765",
                                           "rig": "orin_nx_01"}}
    setup = energy_setup_from_raw(raw)
    assert (setup.energy_backend, setup.service_url, setup.service_rig) == (
        "service", "http://127.0.0.1:8765", "orin_nx_01")
    assert setup.registry_contract_valid, setup.registry_contract_errors
    again = setup_from_mapping({"setup_id": "orin_hailo8", **setup.to_dict()})
    assert (again.energy_backend, again.service_url, again.service_rig) == ("service", "http://127.0.0.1:8765",
                                                                            "orin_nx_01")


def test_collector_default_keeps_serialization():
    setup = energy_setup_from_raw({"id": "a", "energy": {"enabled": True, "urecs_address": "192.168.0.197"}})
    assert setup.energy_backend == "collector"
    assert not {"energy_backend", "service_url", "service_rig"} & set(setup.to_dict())


@pytest.mark.parametrize("energy, error", [
    ({"backend": "magic"}, "setup_energy_backend_invalid"),
    ({"backend": "service"}, "setup_energy_rig_missing_for_service_backend"),
    ({"backend": "service", "rig": "r", "service_url": "ftp://x"}, "setup_energy_service_url_invalid"),
])
def test_setup_field_errors(energy, error):
    setup = energy_setup_from_raw({"id": "a", "energy": {"enabled": True, "urecs_address": "192.168.0.197",
                                                         **energy}})
    assert error in setup.registry_contract_errors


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


# ---------- whole measurement ----------
def test_measurement_over_the_service(stub, tmp_path):
    out = run_fast_firmware_measurement("echo hello; echo done >&2", tmp_path / "m",
                                        setup=service_setup(stub.url, idle_baseline_w=5.0),
                                        defaults=defaults(), run_count=2, duration_s=1.0, setup_id="orin_hailo8",
                                        run_id="r1")
    assert out["ok"], out.get("error")
    assert out["energy_backend"] == "service" and out["valid_postprocessed_runs"] == 2
    assert out["avg_energy_total_j"] == pytest.approx(12.0)
    assert out["avg_power_w"] == pytest.approx(12.0)
    assert out["avg_energy_dynamic_j"] == pytest.approx(12.0 - 5.0 * 1.0)      # idle baseline applied by the tool
    assert out["service_calibrations"] == ["cal-urecs1-1"]
    assert out["provenance"]["calibrations"] == ["cal-urecs1-1"]
    assert out["scientific_primary_claim_eligible"] is False
    run = out["runs"][0]
    assert run["full_system_current_scale_status"] == "replaced_by_service_calibration"
    assert run["workload_rc"] == 0 and run["workload_timing"]["status"] == "ok"
    run_dir = Path(run["run_dir"])
    assert (run_dir / "workload_stdout.log").read_text().strip() == "hello"
    assert (run_dir / "service_result.json").is_file()
    assert json.loads((tmp_path / "m" / "energy_summary.json").read_text())["ok"] is True
    assert stub.markers == ["command:begin", "command:end"]
    assert stub.lease_holder is None                                  # released at the end
    assert all(h.get("X-Lease") == "L1" for m, p, b, h in stub.calls if p.endswith("/markers"))


def test_failing_workload_is_not_valid(stub, tmp_path):
    out = run_fast_firmware_measurement("exit 3", tmp_path / "m", setup=service_setup(stub.url),
                                        defaults=defaults(), run_count=1, duration_s=1.0)
    assert not out["ok"] and out["status"] == "failed"
    assert "rc=3" in out["error"]


def test_invalid_service_window_is_not_valid(tmp_path):
    s = Stub(quality="gaps")
    try:
        out = run_fast_firmware_measurement("true", tmp_path / "m", setup=service_setup(s.url),
                                            defaults=defaults(), run_count=1, duration_s=1.0)
    finally:
        s.close()
    assert not out["ok"] and "gaps" in out["error"]


def test_lease_held_by_someone_else(stub, tmp_path):
    stub.lease_holder = "other"
    out = run_fast_firmware_measurement("true", tmp_path / "m", setup=service_setup(stub.url),
                                        defaults=defaults(), run_count=1, duration_s=1.0)
    assert not out["ok"] and out["status"] == "service_lease_held"


def test_chapter4_method_keeps_the_fs_scale_path(tmp_path):
    s = Stub(method="chapter4")
    try:
        out = run_fast_firmware_measurement("true", tmp_path / "m", setup=service_setup(s.url),
                                            defaults=defaults(), run_count=1, duration_s=1.0)
    finally:
        s.close()
    assert out["ok"]
    assert out["runs"][0]["full_system_current_scale_status"] == "not_configured_identity"
    assert out["energy_calibrated_input_unsubtracted"] is False


def test_claim_options_are_refused(stub, tmp_path):
    with pytest.raises(ValueError, match="preflight_command"):
        run_fast_firmware_measurement("true", tmp_path / "m", setup=service_setup(stub.url), defaults=defaults(),
                                      run_count=1, duration_s=1.0, preflight_command="x")


def test_missing_rig(tmp_path):
    setup = EnergySetup(setup_id="a", energy_backend="service", service_url="http://127.0.0.1:9")
    out = run_fast_firmware_measurement("true", tmp_path / "m", setup=setup, defaults=defaults(), run_count=1,
                                        duration_s=1.0)
    assert out["status"] == "service_rig_missing"


# ---------- power control behind the client ----------
def test_switch_via_service(stub):
    energy = {"backend": "service", "service_url": stub.url, "rig": "orin_nx_01"}
    out = sc.switch_via_service(energy, "jetson", "off")
    assert out["controller_acknowledged"] and out["physical_state_confirmed"]
    assert out["service_board"] == "urecs1"
    out = sc.switch_via_service(energy, "m2", "on")
    assert out["physical_state_confirmed"]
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
def test_against_urecs_control_fake(tmp_path, monkeypatch):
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
    add_fake(svc)
    srv = ApiServer(svc, "127.0.0.1", 0).start()
    try:
        out = run_fast_firmware_measurement(
            "sleep 0.5", tmp_path / "m", setup=service_setup(f"http://127.0.0.1:{srv.port}"),
            defaults=EnergyDefaults(pre_duration_s=0.2, post_duration_s=0.1), run_count=2, duration_s=1.0)
        energy = {"backend": "service", "service_url": f"http://127.0.0.1:{srv.port}", "rig": "orin_nx_01"}
        switched = [sc.switch_via_service(energy, "jetson", t, node_wait_s=5) for t in ("on", "off")]
    finally:
        srv.stop()
        svc.close(close_links=True)
    assert out["ok"], out.get("error") or out["runs"]
    assert out["service_methods"] == ["chapter4"]
    run = out["runs"][0]
    assert 0.45 < run["active_duration_s"] < 0.8
    assert run["service_quality"] == "ok" and run["service_dropped_samples"] == 0
    assert run["avg_power_w"] > 1.0
    assert [x["physical_state_confirmed"] for x in switched] == [True, True]
