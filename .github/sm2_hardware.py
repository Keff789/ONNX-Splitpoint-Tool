#!/usr/bin/env python3
"""Run the existing, bounded local CUDA/DFC diagnostic after manual opt-in.

The host supplies the production lock via a per-connection systemd OpenFile
service at INTERLOCK_SOCKET, or the original read-only PRODUCTION_INTERLOCK
bind. A different inode would not exclude production campaigns. This helper
never opens production configuration, contacts a Jetson, builds a model, or
measures energy. Both services must set SM2_PRODUCTION_INTERLOCK to the exact
absolute production lock path. Its child keeps the CI account's separate HOME.
"""
from __future__ import annotations

import argparse
import array
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_INTERLOCK = Path("/run/onnx-sm2-ci/production-workflow.lock")
INTERLOCK_SOCKET = Path("/run/onnx-sm2-ci/production-interlock.sock")
FD_MESSAGE = b"SM2_INTERLOCK_FD_V1"
SMOKE = ROOT / "scripts/hailo_gpu_diagnostics/collect.py"
COMPUTE_CHECKS = {"matmul_gpu", "conv2d_gpu", "xla_math_gpu", "xla_conv2d_gpu"}


class CampaignBusyError(RuntimeError):
    pass


def production_source() -> str:
    value = os.environ.get("SM2_PRODUCTION_INTERLOCK", "")
    path = Path(value)
    if (not value or value != value.strip() or not path.is_absolute() or value.startswith("//") or "\0" in value
            or str(path) != value or ".." in path.parts
            or path.name != "workflow_platform_interlock.lock"):
        raise ValueError("SM2_PRODUCTION_INTERLOCK must name the exact absolute workflow_platform_interlock.lock path")
    return value


def validate_lock_descriptor(descriptor: int, expected_source: str | None = None):
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY:
        raise ValueError("Production interlock must be a read-only regular file descriptor")
    if expected_source is not None and os.readlink(f"/proc/self/fd/{descriptor}") != expected_source:
        raise ValueError("Received descriptor is not the canonical production interlock")
    return info


def peer_uid(connection: socket.socket) -> int:
    return struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


def send_interlock(connection: socket.socket, descriptor: int) -> None:
    """Send only the systemd-provided read-only lock to the same account."""
    validate_lock_descriptor(descriptor, production_source())
    if connection.family != socket.AF_UNIX or connection.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM:
        raise ValueError("Expected an accepted local stream socket")
    if connection.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) or peer_uid(connection) != os.geteuid():
        raise ValueError("Only the dedicated runner account may receive the interlock")
    connection.settimeout(3)
    rights = array.array("i", [descriptor])
    if connection.sendmsg([FD_MESSAGE], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)]) != len(FD_MESSAGE):
        raise ValueError("Incomplete interlock descriptor response")


def activated_descriptors() -> dict[str, int]:
    if int(os.environ.get("LISTEN_PID", "0")) != os.getpid() or os.environ.get("LISTEN_FDS") != "2":
        raise ValueError("Requires exactly one systemd connection and one OpenFile")
    names = os.environ.get("LISTEN_FDNAMES", "").split(":")
    if len(names) != 2 or set(names) != {"connection", "production_interlock"}:
        raise ValueError("Unexpected systemd descriptor names")
    return dict(zip(names, (3, 4)))


def serve_interlock_once() -> int:
    """Accept=yes gives every request its own independently opened OpenFile.

    Never reuse a stored descriptor in a persistent broker: SCM_RIGHTS shares
    open-file-description flock ownership, so those clients would share locks.
    This service sends one FD and exits; only the receiver/diagnostic retains it.
    """
    descriptors = activated_descriptors()
    descriptor = descriptors["production_interlock"]
    try:
        with socket.socket(fileno=descriptors["connection"]) as connection:
            send_interlock(connection, descriptor)
    finally:
        os.close(descriptor)
    return 0


def receive_interlock(path: Path = INTERLOCK_SOCKET) -> int:
    expected_source = production_source()
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("Expected the private runner-owned systemd interlock socket")
    received = []
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(5)
            connection.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
            connection.connect(str(path))
            # SO_PEERCRED on a systemd-created listening socket identifies
            # PID 1, not the ghrunner service that sends the message. Require
            # the kernel-authenticated sender credentials on that message.
            data, ancillary, flags, _ = connection.recvmsg(len(FD_MESSAGE) + 1,
                socket.CMSG_SPACE(array.array("i").itemsize) + socket.CMSG_SPACE(12), socket.MSG_CMSG_CLOEXEC)
            credentials = []
            for level, kind, value in ancillary:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    rights = array.array("i")
                    rights.frombytes(value[:len(value) - len(value) % rights.itemsize])
                    received.extend(rights)
                elif level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS and len(value) == 12:
                    credentials.append(struct.unpack("3i", value))
            if (data != FD_MESSAGE or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC) or len(received) != 1
                    or len(credentials) != 1 or credentials[0][1] != os.geteuid()):
                raise ValueError("Expected exactly one complete interlock descriptor response")
        descriptor = received[0]
        validate_lock_descriptor(descriptor, expected_source)
        os.set_inheritable(descriptor, False)
        received.clear()
        return descriptor
    finally:
        for descriptor in received:
            os.close(descriptor)


@contextmanager
def production_interlock(path: Path | None = None):
    """Hold the existing Linux flock inode without creating or changing files.

    The path argument supports synthetic lock tests; the CLI always uses the
    fixed host-provisioned socket/bind. An inherited descriptor keeps exclusion alive
    if the wrapper exits before the supervised diagnostic does.
    """
    production_source()  # Also require explicit configuration for the original bind fallback.
    if path is None:
        try:
            descriptor = receive_interlock()
        except FileNotFoundError:
            path = PRODUCTION_INTERLOCK
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    else:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        opened = validate_lock_descriptor(descriptor)
        if path is not None:
            current = path.stat(follow_symlinks=False)
            if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                raise ValueError("Production interlock must be the existing regular bind-mounted file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CampaignBusyError("Production workflow/platform interlock is busy") from exc
        yield descriptor
    finally:
        os.close(descriptor)


def _read_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected an object in " + str(path))
    return data


def verified_compute_pass(output: Path, family: str, returncode: int) -> bool:
    """Require fresh production-worker evidence, including proved cleanup."""
    collections = list((output / "diagnostic").glob("hailo_gpu_compute_r1_*/collection_summary.json"))
    if returncode != 0 or len(collections) != 1:
        return False
    summary = _read_object(collections[0])
    rows = summary.get("families")
    if not (summary.get("schema") == "hailo-gpu-smoke-collection-r1"
            and summary.get("status") == "compute_pass"
            and summary.get("diagnostic_only") is True
            and summary.get("model_compiler_invoked") is False
            and summary.get("expected_families") == [family]
            and isinstance(rows, list) and len(rows) == 1):
        return False
    row = rows[0]
    process = row.get("process", {})
    if not (row.get("family") == family and row.get("status") == "compute_pass"
            and process.get("returncode") == 0
            and process.get("cleanup_complete") is True
            and process.get("timed_out") is False
            and process.get("unexpected_live_processes_after_worker_exit") is False):
        return False
    worker = _read_object(collections[0].parent / family / "gpu_compute_result.json")
    checks = {item.get("name"): item for item in worker.get("checks", []) if isinstance(item, dict)}
    if not (worker.get("schema") == "hailo-gpu-compute-smoke-r1"
            and worker.get("family") == family and worker.get("status") == "compute_pass"
            and worker.get("model_compiler_invoked") is False
            and all(checks.get(name, {}).get("status") == "pass" for name in COMPUTE_CHECKS | {"dfc_sdk_import"})):
        return False
    for name in COMPUTE_CHECKS:
        detail = checks[name].get("detail", {})
        device = str(detail.get("device", "")).upper()
        if not (("/DEVICE:GPU:" in device or device.startswith("/GPU:"))
                and detail.get("cpu_fallback_accepted") is False):
            return False
    return True


def run_diagnostic(command: list[str], output: Path, descriptor: int) -> tuple[int, bool]:
    """Let the existing diagnostic supervise and clean up its own workers."""
    cancelled = False
    with (output / "dispatch.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   pass_fds=(descriptor,), start_new_session=True)
        previous = {}

        def cancel(signum, frame):
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                # collect.py handles KeyboardInterrupt in its existing owned
                # process cleanup path. Never kill unrelated process groups.
                try:
                    process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass

        try:
            for name in (signal.SIGINT, signal.SIGTERM):
                previous[name] = signal.signal(name, cancel)
            return process.wait(), cancelled
        finally:
            for name, handler in previous.items():
                signal.signal(name, handler)


def emit(status: str, **values) -> None:
    print("SM2_HARDWARE_STATUS=" + status, flush=True)
    print(json.dumps({"status": status, **values}, sort_keys=True), flush=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--serve-interlock-once"]:
        try:
            return serve_interlock_once()
        except (OSError, ValueError) as exc:
            emit("configuration_error", reason=str(exc), hardware_started=False)
            return 78
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-hardware", action="store_true", help="Explicit manual authorization for this local GPU diagnostic")
    parser.add_argument("--dfc-venv", required=True, type=Path, help="Existing dedicated read-only DFC venv; never installed or repaired here")
    parser.add_argument("--family", choices=("hailo8", "hailo10h"), default="hailo8")
    parser.add_argument("--gpu", default="0", help="One GPU index or UUID")
    parser.add_argument("--timeout", type=int, default=120, help="Worker budget, 10 to 180 seconds, plus existing bounded cleanup")
    parser.add_argument("--output-dir", required=True, type=Path, help="New diagnostic directory outside the checkout")
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    hardware_started = False
    try:
        if not args.authorize_hardware:
            raise ValueError("Manual --authorize-hardware opt-in is required")
        if sys.platform != "linux":
            raise ValueError("Linux is required")
        if not 10 <= args.timeout <= 180 or not re.fullmatch(r"[0-9]+|GPU-[A-Za-z0-9-]+", args.gpu):
            raise ValueError("Require a single GPU and a timeout from 10 to 180 seconds")
        if output == ROOT or ROOT in output.parents or output.exists():
            raise ValueError("--output-dir must be new and outside the checkout")
        venv = args.dfc_venv.expanduser().resolve()
        if not ((venv / "pyvenv.cfg").is_file() and (venv / "bin/python").is_file()
                and os.access(venv / "bin/python", os.X_OK) and SMOKE.is_file()):
            raise ValueError("Existing DFC venv or production diagnostic is missing")
        command = [sys.executable, "-I", "-B", str(SMOKE),
                   "--venv-hailo8" if args.family == "hailo8" else "--venv-hailo10", str(venv),
                   "--families", args.family, "--gpu", args.gpu, "--timeout", str(args.timeout),
                   "--output-parent", str(output / "diagnostic")]
        with production_interlock() as descriptor:
            output.mkdir(parents=True, exist_ok=False)
            emit("running", output_dir=str(output), command=command,
                 scope="SM2 local CUDA/DFC synthetic compute; no model build, energy or SSH")
            hardware_started = True
            returncode, cancelled = run_diagnostic(command, output, descriptor)
            try:
                passed = not cancelled and verified_compute_pass(output, args.family, returncode)
            except (OSError, ValueError, TypeError, AttributeError):
                passed = False
            result = {"schema": "sm2-ci-hardware-v1", "status": "passed" if passed else "failed",
                      "scope": "local_cuda_dfc_compute", "family": args.family,
                      "returncode": returncode, "cancelled": cancelled,
                      "model_build": "not_run", "energy": "not_run",
                      "remote_accelerator_acceptance": "not_run", "command": command}
            (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            emit(result["status"], output_dir=str(output), result_file=str(output / "result.json"))
            return 0 if passed else 2
    except CampaignBusyError as exc:
        emit("blocked_busy", reason=str(exc), hardware_started=False)
        return 75
    except (OSError, ValueError) as exc:
        emit("failed" if hardware_started else "configuration_error", reason=str(exc),
             hardware_started=hardware_started)
        return 2 if hardware_started else 78


if __name__ == "__main__":
    raise SystemExit(main())
