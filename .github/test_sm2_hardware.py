"""Synthetic-only verification; never imports a vendor runtime or touches hardware."""
import fcntl
import array
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("sm2_hardware", Path(__file__).with_name("sm2_hardware.py"))
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)
PROBE = """import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(75)
finally:
    os.close(fd)
"""


class SyntheticHardwareHelperTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="sm2-hardware-synthetic-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.lock = self.root / "workflow_platform_interlock.lock"
        self.lock.write_bytes(b"existing-owner-metadata\n")
        environment = patch.dict(os.environ, {"SM2_PRODUCTION_INTERLOCK": str(self.lock)})
        environment.start()
        self.addCleanup(environment.stop)

    def probe(self):
        return subprocess.run([sys.executable, "-I", "-B", "-c", PROBE, str(self.lock)], check=False).returncode

    def test_existing_readonly_inode_excludes_other_process_without_writes(self):
        previous = self.lock.stat()
        with HELPER.production_interlock(self.lock) as descriptor:
            self.assertEqual(fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
            self.assertEqual(self.probe(), 75)
        self.assertEqual(self.probe(), 0)
        self.assertEqual(self.lock.read_bytes(), b"existing-owner-metadata\n")
        self.assertEqual(self.lock.stat().st_mtime_ns, previous.st_mtime_ns)

    def test_live_shared_campaign_causes_immediate_nonblocking_rejection(self):
        with self.lock.open("rb") as production:
            fcntl.flock(production, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with self.assertRaises(HELPER.CampaignBusyError):
                with HELPER.production_interlock(self.lock):
                    self.fail("must never enter")

    def test_missing_and_symlink_locks_are_rejected_without_creation(self):
        missing = self.root / "missing.lock"
        with self.assertRaises(FileNotFoundError):
            with HELPER.production_interlock(missing):
                self.fail("must never enter")
        self.assertFalse(missing.exists())
        alias = self.root / "alias.lock"
        alias.symlink_to(self.lock)
        with self.assertRaises(OSError):
            with HELPER.production_interlock(alias):
                self.fail("must never enter")

    def test_inherited_descriptor_retains_lock_until_child_finishes(self):
        child = None
        try:
            with HELPER.production_interlock(self.lock) as descriptor:
                child = subprocess.Popen([sys.executable, "-I", "-B", "-c", "print('ready', flush=True); input()"],
                                         pass_fds=(descriptor,), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                self.assertEqual(child.stdout.readline().strip(), "ready")
            self.assertEqual(self.probe(), 75)
            child.communicate("finish\n", timeout=5)
            self.assertEqual(child.returncode, 0)
            self.assertEqual(self.probe(), 0)
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                child.communicate(timeout=5)

    def descriptor_server(self, count=1, *, raw_descriptors=None):
        path = self.root / "interlock.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(path))
        except BaseException:
            listener.close()
            raise
        path.chmod(0o600)
        listener.listen()
        listener.settimeout(3)
        errors = []

        def serve():
            try:
                for _ in range(count):
                    with listener.accept()[0] as connection:
                        if raw_descriptors is not None:
                            connection.sendmsg([HELPER.FD_MESSAGE], [(socket.SOL_SOCKET, socket.SCM_RIGHTS,
                                               array.array("i", raw_descriptors))])
                        else:
                            # Reproduce systemd OpenFile per invocation, not
                            # a duplicated persistent broker description.
                            descriptor = os.open(self.lock, os.O_RDONLY)
                            try:
                                HELPER.send_interlock(connection, descriptor)
                            finally:
                                os.close(descriptor)
            except BaseException as exc:
                errors.append(exc)
            finally:
                listener.close()

        worker = threading.Thread(target=serve)
        worker.start()
        def finish():
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive(), "synthetic socket service did not exit")
            if errors:
                raise errors[0]
        self.addCleanup(finish)
        return path

    def test_scm_rights_receives_only_same_readonly_inode(self):
        path = self.descriptor_server()
        descriptor = HELPER.receive_interlock(path)
        try:
            self.assertFalse(os.get_inheritable(descriptor))
            self.assertEqual(os.fstat(descriptor).st_ino, self.lock.stat().st_ino)
            self.assertEqual(fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
            with self.assertRaises(OSError):
                os.write(descriptor, b"must not write")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.probe(), 75)
        finally:
            os.close(descriptor)
        self.assertEqual(self.probe(), 0)
        self.assertEqual(self.lock.read_bytes(), b"existing-owner-metadata\n")

    def test_separate_socket_requests_preserve_independent_flock_ownership(self):
        path = self.descriptor_server(count=2)
        first = HELPER.receive_interlock(path)
        second = HELPER.receive_interlock(path)
        try:
            fcntl.flock(first, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.close(first)
            first = None
            fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.probe(), 75)
        finally:
            if first is not None:
                os.close(first)
            os.close(second)

    def test_socket_transport_uses_existing_nonblocking_campaign_admission(self):
        path = self.descriptor_server(count=2)
        receiver = HELPER.receive_interlock
        with patch.object(HELPER, "receive_interlock", side_effect=lambda: receiver(path)):
            with self.lock.open("rb") as production:
                fcntl.flock(production, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with self.assertRaises(HELPER.CampaignBusyError):
                    with HELPER.production_interlock():
                        self.fail("must never start while production owns a shared lock")
            with HELPER.production_interlock():
                self.assertEqual(self.probe(), 75)
        self.assertEqual(self.probe(), 0)

    def test_socket_receiver_rejects_writable_or_foreign_descriptor(self):
        writable = os.open(self.lock, os.O_RDWR)
        self.addCleanup(os.close, writable)
        path = self.descriptor_server(raw_descriptors=[writable])
        with self.assertRaisesRegex(ValueError, "read-only"):
            HELPER.receive_interlock(path)

    def test_socket_receiver_rejects_unexpected_canonical_path(self):
        descriptor = os.open(self.lock, os.O_RDONLY)
        self.addCleanup(os.close, descriptor)
        path = self.descriptor_server(raw_descriptors=[descriptor])
        with patch.dict(os.environ, {"SM2_PRODUCTION_INTERLOCK": str(self.root / "foreign" / self.lock.name)}):
            with self.assertRaisesRegex(ValueError, "canonical"):
                HELPER.receive_interlock(path)

    def test_socket_receiver_rejects_multiple_descriptors(self):
        descriptor = os.open(self.lock, os.O_RDONLY)
        self.addCleanup(os.close, descriptor)
        path = self.descriptor_server(raw_descriptors=[descriptor, descriptor])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            HELPER.receive_interlock(path)

    def test_socket_sender_rejects_a_different_peer_account(self):
        first, second = socket.socketpair()
        descriptor = os.open(self.lock, os.O_RDONLY)
        try:
            with patch.object(HELPER, "peer_uid", return_value=os.geteuid() + 1):
                with self.assertRaisesRegex(ValueError, "runner account"):
                    HELPER.send_interlock(first, descriptor)
        finally:
            first.close()
            second.close()
            os.close(descriptor)

    def test_systemd_activation_requires_exact_names_and_current_pid(self):
        with patch.dict(os.environ, {"LISTEN_PID": str(os.getpid()), "LISTEN_FDS": "2",
                                     "LISTEN_FDNAMES": "production_interlock:connection"}):
            self.assertEqual(HELPER.activated_descriptors(), {"production_interlock": 3, "connection": 4})
            with patch.dict(os.environ, {"LISTEN_FDNAMES": "connection:foreign"}):
                with self.assertRaisesRegex(ValueError, "names"):
                    HELPER.activated_descriptors()
            with patch.dict(os.environ, {"LISTEN_PID": str(os.getpid() + 1)}):
                with self.assertRaisesRegex(ValueError, "systemd"):
                    HELPER.activated_descriptors()

    def test_original_bind_fallback_only_when_socket_is_missing(self):
        with patch.object(HELPER, "receive_interlock", side_effect=FileNotFoundError), patch.object(
                HELPER, "PRODUCTION_INTERLOCK", self.lock):
            with HELPER.production_interlock():
                self.assertEqual(self.probe(), 75)
        with patch.object(HELPER, "receive_interlock", side_effect=ValueError("invalid descriptor")):
            with self.assertRaisesRegex(ValueError, "invalid descriptor"):
                with HELPER.production_interlock():
                    self.fail("must never fall back after invalid response")

    def test_explicit_canonical_source_environment_is_required_for_both_transports(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "SM2_PRODUCTION_INTERLOCK"):
                HELPER.receive_interlock(self.root / "absent.sock")
            with self.assertRaisesRegex(ValueError, "SM2_PRODUCTION_INTERLOCK"):
                with HELPER.production_interlock(self.lock):
                    self.fail("must never open the bind without explicit source configuration")
            first, second = socket.socketpair()
            descriptor = os.open(self.lock, os.O_RDONLY)
            try:
                with self.assertRaisesRegex(ValueError, "SM2_PRODUCTION_INTERLOCK"):
                    HELPER.send_interlock(first, descriptor)
            finally:
                first.close()
                second.close()
                os.close(descriptor)

    def test_source_environment_rejects_noncanonical_or_wrong_basename_paths(self):
        for value in ("", "relative/workflow_platform_interlock.lock", "~/workflow_platform_interlock.lock",
                      "/private/other.lock", "/private/../workflow_platform_interlock.lock",
                      "/private/./workflow_platform_interlock.lock", "/private//workflow_platform_interlock.lock",
                      "//private/workflow_platform_interlock.lock",
                      "/private/workflow_platform_interlock.lock "):
            with self.subTest(value=value), patch.dict(os.environ, {"SM2_PRODUCTION_INTERLOCK": value}):
                with self.assertRaisesRegex(ValueError, "exact absolute"):
                    HELPER.production_source()
        with patch.dict(os.environ, {"SM2_PRODUCTION_INTERLOCK": "/private/tool/locks/workflow_platform_interlock.lock"}):
            self.assertEqual(HELPER.production_source(), "/private/tool/locks/workflow_platform_interlock.lock")

    def cli(self, *extra):
        return HELPER.main(["--dfc-venv", str(self.root / "venv"), "--output-dir", str(self.root / "output"), *extra])

    def test_manual_authorization_is_required_before_any_dispatch(self):
        with patch.object(HELPER, "run_diagnostic", side_effect=AssertionError("hardware forbidden")):
            self.assertEqual(self.cli(), 78)
        self.assertFalse((self.root / "output").exists())

    def test_busy_cli_never_starts_smoke_or_creates_output(self):
        venv = self.root / "venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("synthetic-only fixture\n")
        (venv / "bin/python").symlink_to(sys.executable)
        original_lock = HELPER.production_interlock
        with self.lock.open("rb") as production:
            fcntl.flock(production, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with patch.object(HELPER, "production_interlock", side_effect=lambda: original_lock(self.lock)):
                with patch.object(HELPER, "run_diagnostic", side_effect=AssertionError("hardware forbidden")):
                    self.assertEqual(self.cli("--authorize-hardware"), 75)
        self.assertFalse((self.root / "output").exists())

    def fixture_evidence(self):
        output = self.root / "fixture-output"
        collection = output / "diagnostic/hailo_gpu_compute_r1_fixture"
        worker_dir = collection / "hailo8"
        worker_dir.mkdir(parents=True)
        process = {"returncode": 0, "cleanup_complete": True, "timed_out": False,
                   "unexpected_live_processes_after_worker_exit": False}
        summary = {"schema": "hailo-gpu-smoke-collection-r1", "status": "compute_pass", "diagnostic_only": True,
                   "model_compiler_invoked": False, "expected_families": ["hailo8"],
                   "families": [{"family": "hailo8", "status": "compute_pass", "process": process}]}
        checks = [{"name": name, "status": "pass", "detail": {"device": "/device:GPU:0", "cpu_fallback_accepted": False}}
                  for name in sorted(HELPER.COMPUTE_CHECKS | {"dfc_sdk_import"})]
        worker = {"schema": "hailo-gpu-compute-smoke-r1", "family": "hailo8", "status": "compute_pass",
                  "model_compiler_invoked": False, "checks": checks}
        (collection / "collection_summary.json").write_text(json.dumps(summary))
        (worker_dir / "gpu_compute_result.json").write_text(json.dumps(worker))
        return output, collection, worker, summary

    def test_exit_zero_alone_never_produces_pass(self):
        self.assertFalse(HELPER.verified_compute_pass(self.root, "hailo8", 0))

    def test_synthetic_artifact_validator_accepts_complete_bound_fixture(self):
        output, collection, worker, summary = self.fixture_evidence()
        self.assertTrue(HELPER.verified_compute_pass(output, "hailo8", 0))
        self.assertFalse(HELPER.verified_compute_pass(output, "hailo10h", 0))
        self.assertFalse(HELPER.verified_compute_pass(output, "hailo8", 2))

    def test_synthetic_artifact_validator_rejects_cpu_fallback(self):
        output, collection, worker, summary = self.fixture_evidence()
        worker["checks"][0]["detail"]["device"] = "/device:CPU:0"
        (collection / "hailo8/gpu_compute_result.json").write_text(json.dumps(worker))
        self.assertFalse(HELPER.verified_compute_pass(output, "hailo8", 0))

    def test_synthetic_artifact_validator_rejects_unproven_cleanup(self):
        output, collection, worker, summary = self.fixture_evidence()
        summary["families"][0]["process"]["cleanup_complete"] = False
        (collection / "collection_summary.json").write_text(json.dumps(summary))
        self.assertFalse(HELPER.verified_compute_pass(output, "hailo8", 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
