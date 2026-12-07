"""u.RECS Control service as the energy acquisition backend (docs/messdienst-design.md, Phase 4).

The tool's measurement chain stays as it is: duration probe, task budgets, preflight, capture
admission, process ownership, retries, the command-window binding v2, ``power_calculations``
and the Chapter-4 shadow comparison.  Only the acquisition process changes:

* ``resources/urecs_control/urecs-data-collector`` (``capture_main`` below) takes exactly the
  arguments of the native ``urecs-data-collector``.  Instead of reading UDP 3000 itself it asks
  the u.RECS Control service for a measurement session, runs the command between a ``begin`` and
  an ``end`` marker and writes ``fast_firmware.parquet`` plus ``command_window_markers.json``
  (schema v2) into the storage directory, as the native collector does.  The service's own
  result goes next to them as ``service_result.json``.
* Configure it as ``energy_defaults.collector_binary`` (with its ``collector_sha256``): every
  binding of the tool (start snapshot, method manifest, frozen-binary check) then covers it.
* After ``power_calculations`` (Chapter 4 on the very same trace and window), a rig with a
  service input calibration replaces energy and power by the calibrated values
  (:func:`apply_service_calibration`); the tool's Full-System current scale is then not applied.
* Platform power control of a setup with ``energy.backend: service`` switches Jetson and the
  upper M.2 slot through the service with explicit targets (:func:`switch_via_service`).

Standard library only: the capture entry point runs under any Python 3.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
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
SERVICE_URL_ENV = "URECS_CONTROL_URL"
DEFAULT_CHANNEL = "system"
WINDOW_NAME = "command"
CLIENT_NAME = "onnx-splitpoint-tool"
MARKER_SCHEMA = "urecs-data-collector/command-window-markers"
SERVICE_RESULT_FILE = "service_result.json"
SERVICE_COLLECTOR_TAG = "urecs-control service collector"
SERVICE_COLLECTOR_PATH = (Path(__file__).resolve().parents[1] / "resources" / "urecs_control"
                          / "urecs-data-collector")


class ServiceError(RuntimeError):
    """An error answer of the service (``code`` as in its REST API) or no answer at all."""

    def __init__(self, code: str, message: str, status: int | None = None, details: Any = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)
        self.status = status
        self.details = details


class ServiceClient:
    """Minimal REST client of u.RECS Control."""

    def __init__(self, url: str | None = None, *, timeout_s: float = 30.0,
                 token: str | None = None, client_name: str = CLIENT_NAME) -> None:
        url = str(url or os.environ.get(SERVICE_URL_ENV) or DEFAULT_SERVICE_URL).strip().rstrip("/")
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
    def _request(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> urllib.request.Request:
        data = json.dumps(dict(body)).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json", "X-Client": self.client_name}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.lease:
            headers["X-Lease"] = self.lease
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return urllib.request.Request(self.base + path, data=data, method=method, headers=headers)

    def _open(self, req: urllib.request.Request, timeout_s: float | None):
        try:
            return urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s)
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

    def call(self, method: str, path: str, body: Mapping[str, Any] | None = None, *,
             timeout_s: float | None = None) -> dict[str, Any]:
        with self._open(self._request(method, path, body), timeout_s) as resp:
            raw = resp.read()
        return json.loads(raw) if raw else {}

    def download(self, path: str, dest: Path, *, timeout_s: float | None = None) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with self._open(self._request("GET", path), timeout_s or self.timeout_s + 120.0) as resp, \
                tmp.open("wb") as handle:
            shutil.copyfileobj(resp, handle, 1 << 16)
        os.replace(tmp, dest)
        return dest.stat().st_size

    # ---------- operations ----------
    def info(self) -> dict[str, Any]:
        info = self.call("GET", "/info")
        version = info.get("api_version")
        if version not in SUPPORTED_API_VERSIONS:
            raise ServiceError("api_version", f"service api_version {version!r} is not supported "
                               f"(supported: {', '.join(map(str, SUPPORTED_API_VERSIONS))})")
        return info

    def boards(self) -> dict[str, Any]:
        return self.call("GET", "/boards")

    def rigs(self) -> dict[str, Any]:
        return self.call("GET", "/rigs")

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

    def download_fast_trace(self, session: str, board: str, dest: Path) -> int:
        query = urllib.parse.urlencode({"board": board, "kind": "fast", "format": "parquet"})
        return self.download(f"/sessions/{session}/data?{query}", dest)

    def node_power(self, board: str, node: str, action: str, wait_s: float = 0.0) -> dict[str, Any]:
        return self.call("POST", f"/boards/{urllib.parse.quote(board, safe='')}/nodes/{node}/power",
                         {"action": action, "wait_s": float(wait_s)}, timeout_s=self.timeout_s + float(wait_s))

    def m2_power(self, board: str, action: str) -> dict[str, Any]:
        return self.call("POST", f"/boards/{urllib.parse.quote(board, safe='')}/m2/m2/power", {"action": action})

    def rig_for_address(self, address: str) -> tuple[str, str, dict[str, Any]]:
        """(rig, board, rig description) of the single-board rig whose board has this address."""
        boards = [name for name, b in self.boards().items() if str(b.get("address") or "") == address]
        if len(boards) != 1:
            raise ServiceError("not_found", f"u.RECS Control has {len(boards)} boards with address {address!r}")
        rigs = {name: r for name, r in self.rigs().items() if list(r.get("boards") or []) == boards}
        if len(rigs) != 1:
            raise ServiceError("not_found", f"u.RECS Control has {len(rigs)} single-board rigs on board "
                               f"{boards[0]!r}; exactly one is needed")
        (rig, desc), = rigs.items()
        return rig, boards[0], desc


# ---------- result mapping ----------
def summary_from_service_result(result: Mapping[str, Any], *, channel: str = DEFAULT_CHANNEL,
                                window: str = WINDOW_NAME) -> dict[str, Any]:
    """One window/channel of a service result in the summary keys of the tool."""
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
        "service_first_sample_index": ch.get("first_sample_index"),
        "service_last_sample_index": ch.get("last_sample_index"),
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


# ---------- post-processing: calibrated energy ----------
CHAPTER4_AGREEMENT_PCT = 0.1


def apply_service_calibration(summary: Mapping[str, Any], storage_dir: Path) -> tuple[dict[str, Any], bool]:
    """Replace power_calculations' Chapter-4 energy by the service's calibrated energy.

    Returns (summary, calibrated).  Only when the storage holds a service result whose
    ``command`` window was evaluated with method ``calibrated`` and the service's Chapter-4
    energy on the same samples agrees with power_calculations (same trace, same window).
    """
    out = dict(summary)
    path = Path(storage_dir) / SERVICE_RESULT_FILE
    if not path.is_file():
        return out, False
    try:
        raw = path.read_bytes()
        result = json.loads(raw)
    except (OSError, ValueError) as exc:
        out["service_calibration_status"] = f"service_result_unreadable: {exc}"
        return out, False
    s = summary_from_service_result(result)
    out["service_result_path"] = str(path)
    out["service_result_sha256"] = hashlib.sha256(raw).hexdigest()
    out["service_method"] = s.get("service_method")
    out["service_session"] = result.get("session")
    out["service_provenance"] = result.get("provenance") or {}
    if s.get("service_method") != "calibrated":
        out["service_calibration_status"] = "not_calibrated"
        return out, False
    old = _num(out.get("energy_total_j"))
    duration = _num(out.get("active_duration_s"))
    chapter4 = s.get("service_chapter4_energy_j")
    out["service_chapter4_energy_j"] = chapter4
    out["service_chapter4_agreement_pct"] = (None if not old or chapter4 is None
                                             else (chapter4 - old) / old * 100.0)
    agree = (old is not None and chapter4 is not None and old > 0
             and abs(chapter4 - old) / old * 100.0 <= CHAPTER4_AGREEMENT_PCT)
    if not (agree and s.get("service_valid_for_final_energy") and s.get("energy_total_j") is not None):
        out["service_calibration_status"] = "rejected_chapter4_mismatch_or_invalid"
        return out, False
    energy = float(s["energy_total_j"])
    out.update({
        "power_calculations_chapter4_energy_total_j": old,
        "power_calculations_chapter4_avg_power_w": out.get("avg_power_w"),
        "energy_total_j": energy,
        "avg_power_w": energy / duration if duration else s.get("avg_power_w"),
        "service_calibration": s.get("service_calibration"),
        "service_shift_v": s.get("service_shift_v"),
        "service_calibration_status": "applied",
        "energy_semantics": "service_calibrated_input_energy_unsubtracted",
    })
    for key in ("max_frame_energy_j", "idle_frame_energy_j"):       # Chapter-4 frame values do not apply
        if key in out:
            out[f"power_calculations_{key}"] = out.pop(key)
    return out, True


def service_calibration_gate_status(entry: Mapping[str, Any], setup: Any, channel: str = DEFAULT_CHANNEL) -> str:
    """FS calibration status of one run whose energy came from the service calibration.

    ``pass_service_calibration`` only when the calibrated energy was applied and the
    calibration the service used (id and document SHA-256 from the session provenance)
    is exactly the one pinned in the setup (``energy.service_calibration`` /
    ``energy.service_calibration_sha256``).  Without ``applied`` the caller falls back to
    the tool's own FS checks.
    """
    if entry.get("service_calibration_status") != "applied":
        return ""
    pinned_id = str(getattr(setup, "service_calibration", "") or "")
    pinned_sha = str(getattr(setup, "service_calibration_sha256", "") or "").lower()
    if not pinned_id or not pinned_sha:
        return "service_calibration_not_pinned_in_setup"
    used = ((entry.get("service_provenance") or {}).get("calibrations") or {}).get(channel) or {}
    if used.get("calibration") != pinned_id or str(used.get("sha256") or "").lower() != pinned_sha:
        return "service_calibration_differs_from_pinned"
    if entry.get("service_calibration") != pinned_id:
        return "service_calibration_differs_from_pinned"
    return "pass_service_calibration"


# ---------- the collector-compatible acquisition process ----------
def is_service_collector(path: Any) -> bool:
    try:
        with open(os.path.expanduser(str(path or "")), "rb") as handle:
            return SERVICE_COLLECTOR_TAG.encode() in handle.read(4096)
    except OSError:
        return False


def _duration_s(text: str) -> float:
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*(ms|s|sec|m|min)?\s*", text)
    if not m:
        raise ValueError(f"unsupported duration {text!r}")
    value, unit = float(m.group(1)), (m.group(2) or "s")
    return value / 1000.0 if unit == "ms" else value * 60.0 if unit in ("m", "min") else value


def _parse_collector_args(argv: list[str]) -> dict[str, Any]:
    opts: dict[str, Any] = {"pre_s": 5.0, "post_s": 5.0, "run_id": "", "window_id": "", "source": None,
                            "channel": 0, "sample_rate": 2000}
    i = 0
    while i < len(argv):
        arg = argv[i]
        key, eq, value = arg.partition("=")
        if key in ("--run-id", "--window-id") and not eq:
            i += 1
            value = argv[i]
        if key in ("-s", "--storage-path"):
            opts["storage"] = value
        elif key in ("-d", "--duration"):
            opts["duration_s"] = _duration_s(value)
        elif key in ("-b", "--pre-duration"):
            opts["pre_s"] = _duration_s(value)
        elif key in ("-e", "--post-duration"):
            opts["post_s"] = _duration_s(value)
        elif key in ("-c", "--command"):
            opts["command"] = value
        elif key == "--run-id":
            opts["run_id"] = value
        elif key == "--window-id":
            opts["window_id"] = value
        elif key == "fast-firmware":
            opts["source"] = "fast-firmware"
        elif key == "--address":
            opts["address"] = value
        elif key == "--data-port":
            opts["data_port"] = int(value)
        elif key == "--channel":
            opts["channel"] = int(value)
        elif key == "--sample-rate":
            opts["sample_rate"] = int(value)
        elif key == "--service-url":
            opts["service_url"] = value
        elif key == "--rig":
            opts["rig"] = value
        else:
            raise ValueError(f"unsupported argument {arg!r}")
        i += 1
    missing = [k for k in ("storage", "duration_s", "command", "address") if not opts.get(k)]
    if opts["source"] != "fast-firmware":
        missing.append("fast-firmware")
    if missing:
        raise ValueError("missing arguments: " + ", ".join(missing))
    return opts


def _log(message: str, stream=None) -> None:
    now = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time() * 1000) % 1000:03d}Z"
    print(f"{now} INFO  [urecs_control_service_collector] {message}", file=stream or sys.stdout, flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clock_pair(origin_mono: int) -> tuple[int, int, int]:
    """(realtime ns, monotonic ns since origin, read uncertainty ns)."""
    a = time.monotonic_ns()
    real = time.time_ns()
    b = time.monotonic_ns()
    return real, (a + b) // 2 - origin_mono, b - a


def _marker_document(opts: Mapping[str, Any], ch: Mapping[str, Any], proc: Mapping[str, Any],
                     session: str, trace: Path) -> dict[str, Any]:
    """command_window_markers.json (schema v2) for the command window of a service session."""
    return {
        "schema": MARKER_SCHEMA,
        "schema_version": 2,
        "run_id": opts.get("run_id") or session,
        "window_id": opts.get("window_id") or WINDOW_NAME,
        "command": {
            "text": opts["command"],
            "argv": [opts["command"]],
            "start_definition": "service collector timestamp immediately before subprocess.Popen, after u.RECS "
                                "Control accepted the begin marker",
            "end_definition": "service collector timestamp immediately after Popen.wait returned, before the end "
                              "marker was sent to u.RECS Control",
            "process_rc": proc["rc"],
            "process_id": proc["pid"],
            "process_error": proc.get("error"),
            "start_realtime_ns": proc["start_realtime_ns"],
            "end_realtime_ns": proc["end_realtime_ns"],
            "start_monotonic_ns": proc["start_monotonic_ns"],
            "end_monotonic_ns": proc["end_monotonic_ns"],
            "start_clock_read_uncertainty_ns": proc["start_clock_read_uncertainty_ns"],
            "end_clock_read_uncertainty_ns": proc["end_clock_read_uncertainty_ns"],
        },
        "stream": {
            "source": "fast_firmware",
            "trace_path": trace.name,
            "trace_path_base": "directory containing command_window_markers.json",
            "sample_rate_hz": int(ch["rate_hz"]),
            "first_sample_index": ch.get("first_sample_index"),
            "last_sample_index": ch.get("last_sample_index"),
            "total_samples": ch.get("total_samples"),
            "boundary_uncertainty_samples": ch.get("boundary_uncertainty_samples"),
            "start_boundary_uncertainty_samples": ch.get("start_boundary_uncertainty_samples"),
            "end_boundary_uncertainty_samples": ch.get("end_boundary_uncertainty_samples"),
            "boundary_uncertainty_description": "window bounds from the u.RECS Control begin/end markers: start one "
                                                "UDP packet, end the rows of the first complete packet after the "
                                                "end marker; transport latency not calibrated",
            "dropped_samples": ch.get("dropped_samples") if ch.get("dropped_samples") is not None else 0,
            "dropped_samples_in_window": ch.get("dropped_samples"),
            "duplicate_count_in_window": ch.get("duplicate_count"),
            "reorder_count_in_window": ch.get("reorder_count"),
            "trace_covers_window": ch.get("trace_covers_window") is True,
        },
        "clock": {"realtime": "time.time_ns of the service collector",
                  "monotonic": "time.monotonic_ns of the service collector, relative to its start",
                  "monotonic_origin_realtime_ns": proc["origin_realtime_ns"]},
        "integrity": {"marker_path": "command_window_markers.json", "trace_path": trace.name,
                      "trace_sha256": _sha256(trace), "service_session": session},
        "valid_for_final_energy": ch.get("valid_for_final_energy") is True,
        "validation_errors": list(ch.get("validation_errors") or []),
    }


def capture_main(argv: list[str] | None = None) -> int:
    """``urecs-data-collector`` command line, acquisition through u.RECS Control."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        opts = _parse_collector_args(argv)
    except (ValueError, IndexError) as exc:
        _log(f"ERROR arguments: {exc}", sys.stderr)
        return 2
    _log(f"Arguments {json.dumps(opts, sort_keys=True)}")
    storage = Path(opts["storage"]).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    origin_mono, origin_real = time.monotonic_ns(), time.time_ns()
    client = ServiceClient(opts.get("service_url"))
    session = None
    rig = ""
    child: subprocess.Popen[Any] | None = None

    def on_signal(signum, _frame):
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_signal)
    try:
        info = client.info()
        if opts.get("rig"):
            rig = opts["rig"]
            desc = client.rig(rig)
            boards = list(desc.get("boards") or [])
            if len(boards) != 1:
                raise ServiceError("bad_request", f"rig {rig!r} must have exactly one board, has {boards}")
            board = boards[0]
        else:
            rig, board, desc = client.rig_for_address(opts["address"])
        channel = (desc.get("channels") or {}).get(DEFAULT_CHANNEL) or {}
        if (channel.get("signal") != "input_current" or int(channel.get("rate") or 0) != opts["sample_rate"]
                or opts["channel"] != 0):
            raise ServiceError("bad_request", f"rig {rig!r} channel {DEFAULT_CHANNEL!r} must be input_current at "
                               f"{opts['sample_rate']} Hz (ADC channel 0), is {channel}")
        _log(f"u.RECS Control {info.get('version')} ({info.get('git')}) at {client.url}: rig {rig}, board {board}")
        total = opts["pre_s"] + opts["duration_s"] + opts["post_s"]
        client.acquire_lease(rig, owner=f"{CLIENT_NAME}:{opts.get('window_id') or 'energy'}", ttl_s=total + 300.0)
        started = client.start_session(rig, pre_s=opts["pre_s"], post_s=opts["post_s"],
                                       max_duration_s=min(86400.0, total + 600.0),
                                       label=f"{opts.get('run_id', '')} {opts.get('window_id', '')}".strip(),
                                       client={"tool": CLIENT_NAME, "run_id": opts.get("run_id"),
                                               "window_id": opts.get("window_id"), "storage": str(storage)})
        session = started["session"]
        (storage / "service_session_start.json").write_text(json.dumps(started, indent=2) + "\n")
        _log(f"Starting measurement: session {session}, pre phase done")
        client.marker(session, WINDOW_NAME, "begin", t_client=time.time())
        proc: dict[str, Any] = {"origin_realtime_ns": origin_real}
        r0, m0, u0 = _clock_pair(origin_mono)
        try:
            child = subprocess.Popen([opts["command"]], stdin=subprocess.DEVNULL, start_new_session=True)
            _log(f"Running command: {opts['command']} (pid {child.pid})")
            proc.update(pid=child.pid, error=None)
            rc = child.wait()
        except OSError as exc:
            rc, proc["pid"], proc["error"] = None, 0, f"{type(exc).__name__}: {exc}"
        r1, m1, u1 = _clock_pair(origin_mono)
        proc.update(rc=rc, start_realtime_ns=r0, end_realtime_ns=r1, start_monotonic_ns=m0, end_monotonic_ns=m1,
                    start_clock_read_uncertainty_ns=u0, end_clock_read_uncertainty_ns=u1)
        client.marker(session, WINDOW_NAME, "end", t_client=time.time())
        _log(f"Command finished rc={rc}; post phase {opts['post_s']:g} s")
        stopped = client.stop(session, post_s=opts["post_s"])
        if stopped.get("state") != "done":
            raise ServiceError("session_" + str(stopped.get("state")),
                               str(stopped.get("error") or "session did not finish"))
        result = stopped.get("result") or client.result(session)
        session_done, session = session, None
        trace = storage / "fast_firmware.parquet"
        size = client.download_fast_trace(session_done, board, trace)
        (storage / SERVICE_RESULT_FILE).write_text(json.dumps(result, indent=2, default=str) + "\n")
        window = next((w for w in result.get("windows") or [] if w.get("name") == WINDOW_NAME), None)
        ch = ((window or {}).get("channels") or {}).get(DEFAULT_CHANNEL)
        if not isinstance(ch, Mapping):
            raise ServiceError("bad_result", f"service result has no {WINDOW_NAME}/{DEFAULT_CHANNEL} window")
        doc = _marker_document(opts, ch, proc, session_done, trace)
        (storage / "command_window_markers.json").write_text(json.dumps(doc, indent=2) + "\n")
        for w in result.get("warnings") or []:
            _log(f"WARN service: {w}")
        _log(f"Wrote {size} bytes trace and command-window evidence to {storage}; quality {ch.get('quality')}, "
             f"dropped {ch.get('dropped_samples')}")
        return 0
    except ServiceError as exc:
        _log(f"ERROR u.RECS Control: {exc.code}: {exc.message}", sys.stderr)
        return 3
    except KeyboardInterrupt as exc:
        _log(f"ERROR interrupted ({exc})", sys.stderr)
        return 130
    finally:
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if session:
            try:
                client.cancel(session)
            except ServiceError:
                pass
        if rig:
            try:
                client.release_lease(rig)
            except ServiceError:
                pass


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
    client = client or ServiceClient(str(energy.get("service_url") or "") or None)
    client.info()
    rig = str(energy.get("rig") or "")
    if rig:
        rig_info = client.rig(rig)
        boards = list(rig_info.get("boards") or [])
        if len(boards) != 1:
            raise ServiceError("bad_request", f"rig {rig!r} must have exactly one board for power control, has {boards}")
        board = boards[0]
    else:
        rig, board, rig_info = client.rig_for_address(str(energy.get("urecs_address") or ""))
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


__all__ = [
    "COLLECTOR_BACKEND", "DEFAULT_SERVICE_URL", "ENERGY_BACKENDS", "SERVICE_BACKEND", "SERVICE_COLLECTOR_PATH",
    "ServiceClient", "ServiceError", "apply_service_calibration", "capture_main", "is_service_collector",
    "summary_from_service_result", "switch_via_service",
]
