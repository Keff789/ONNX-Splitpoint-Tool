"""Compiler CI policy tests. No vendor import, compilation, or hardware access."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("sm2_compile", Path(__file__).with_name("sm2_compile.py"))
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


class CompilerSmokePolicyTests(unittest.TestCase):
    def test_existing_fixture_graph_is_reused_with_only_compatibility_metadata(self):
        import onnx
        from PIL import Image

        original = smoke.MODEL_FIXTURE["make_identity_conv_model"]()
        with tempfile.TemporaryDirectory() as directory:
            model_path, calibration = smoke.make_fixture(Path(directory))
            compiled_input = onnx.load(model_path)
            self.assertEqual(compiled_input.graph.SerializeToString(), original.graph.SerializeToString())
            self.assertEqual(smoke.SHAPE, [1, 3, 8, 8])
            self.assertEqual(compiled_input.ir_version, 8)
            self.assertEqual([(op.domain, op.version) for op in compiled_input.opset_import], [("", 13)])
            images = sorted(calibration.glob("*.png"))
            self.assertEqual(len(images), 8)
            for path in images:
                with Image.open(path) as image:
                    self.assertEqual((image.size, image.mode), ((8, 8), "RGB"))

    def test_missing_toolchains_block_with_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"PATH": "/usr/bin:/bin", **{key: str(root / "absent") for key in
                   ("SM2_HAILO8_VENV", "SM2_HAILO10_VENV", "SM2_DEEPX_ROOT", "SM2_DEEPX_VENV")}}
            proc = subprocess.run([sys.executable, "-I", "-B", str(Path(smoke.__file__)),
                                   "--output-dir", str(root / "result")], env=env,
                                  text=True, capture_output=True, timeout=10)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads((root / "result/results.json").read_text())
            self.assertFalse(report["ok"])
            self.assertEqual([(row["backend"], row["status"]) for row in report["checks"][:3]],
                             [(backend, "FAIL") for backend in smoke.BACKENDS])
            self.assertEqual(report["checks"][3]["status"], "NOT_AVAILABLE")

    def test_output_must_be_fresh_and_outside_source(self):
        with self.assertRaisesRegex(ValueError, "outside the source"):
            smoke.fresh_output(str(smoke.REPO / "forbidden-output"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "old.engine").write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "must be empty"):
                smoke.fresh_output(str(root))
            linked = root / "linked"
            linked.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlinks"):
                smoke.fresh_output(str(linked))

    def test_vendor_environment_drops_tokens_and_scopes_all_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / ("nested-output-" * 10)
            scratch = Path(directory) / "scratch"
            with patch.dict(os.environ, {"GH_TOKEN": "do-not-forward", "SSH_AUTH_SOCK": "/old/agent",
                                         "HOME": "/old/home", "DEEPX_COMPILER_VENV": "/old/vendor"}):
                env = smoke.isolated_environment(root, scratch)
            self.assertNotIn("GH_TOKEN", env)
            self.assertNotIn("SSH_AUTH_SOCK", env)
            self.assertEqual(env["USER"], smoke.pwd.getpwuid(os.geteuid()).pw_name)
            self.assertNotIn("DEEPX_COMPILER_VENV", env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertTrue(Path(env["HOME"]).is_relative_to(root))
            self.assertEqual({env[name] for name in ("TMPDIR", "TMP", "TEMP")}, {str(scratch)})
            subprocess.run([sys.executable, "-c", "from multiprocessing.connection import Listener; Listener().close()"],
                           env=env, check=True, timeout=5)
            self.assertEqual(env["ONNX_SPLITPOINT_ARTIFACT_STORE_ENABLED"], "0")

    def test_artifact_must_be_nonempty_and_within_this_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "job"
            job.mkdir()
            artifact = job / "fixture.hef"
            artifact.touch()
            with self.assertRaisesRegex(ValueError, "empty"):
                smoke.verified_artifact(str(artifact), job, ".hef")
            artifact.write_bytes(b"compiler-output")
            self.assertEqual(smoke.verified_artifact(str(artifact), job, ".hef")["artifact_bytes"], 15)
            published = job / "compiled.hef"
            published.symlink_to(artifact)
            self.assertEqual(smoke.verified_artifact(str(published), job, ".hef")["artifact"], str(artifact))
            outside = root / "outside.hef"
            outside.write_bytes(b"unrelated")
            link = job / "linked.hef"
            link.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "outside"):
                smoke.verified_artifact(str(link), job, ".hef")

    def test_hailo_calls_production_cpu_diagnostic_builder(self):
        @dataclass
        class Result:
            ok: bool = True
            skipped: bool = False
            calib_info: dict = None
            hef_path: str = ""

        calls = []
        def fake_build(model, **kwargs):
            calls.append(kwargs)
            out = kwargs["outdir"]
            out.mkdir()
            artifact = out / "compiled.hef"
            artifact.write_bytes(b"test-double-output")
            return Result(hef_path=str(artifact))
        module = types.ModuleType("onnx_splitpoint_tool.hailo_backend")
        module.hailo_build_hef_via_venv = fake_build
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(sys.modules, {module.__name__: module}), patch.object(
                    smoke, "make_fixture", return_value=(root / "fixture.onnx", root / "calibration")):
                row = smoke.compile_one("hailo8", root, {"venv": "/readonly/hailo8"}, 45)
            self.assertEqual(row["status"], "PASS")
        self.assertFalse(calls[0]["force"])
        self.assertFalse(calls[0]["publish_artifacts"])
        self.assertEqual(calls[0]["compute_device"], "cpu")
        self.assertEqual(calls[0]["timeout_s"], 45)
        self.assertEqual(calls[0]["venv_activate"], "/readonly/hailo8/bin/activate")
        self.assertEqual(calls[0]["calib_count"], 8)
        self.assertEqual(calls[0]["net_input_shapes"], {"images": [1, 3, 8, 8]})

    def test_whole_worker_deadline_cleans_nested_owned_session(self):
        # A harmless sleeping process reproduces vendors that fork a new
        # session. The real product registry must terminate both owned PIDs.
        real_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "deepx"
            def sleeper(_command, **kwargs):
                script = ("import pathlib,subprocess,sys,time; "
                          "p=subprocess.Popen([sys.executable,'-I','-c','import time; time.sleep(60)'],start_new_session=True); "
                          "pathlib.Path('child.pid').write_text(str(p.pid)); time.sleep(60)")
                return real_popen([sys.executable, "-I", "-c", script], **kwargs)
            with patch.object(smoke.subprocess, "Popen", side_effect=sleeper):
                row = smoke.supervised("deepx", root, Path(directory) / "scratch", {}, 0.3)
            self.assertEqual(row["status"], "FAIL")
            self.assertIn("exceeded", row["reason"])
            pid = int((root / "child.pid").read_text())
            proc_stat = Path(f"/proc/{pid}/stat")
            if proc_stat.exists():
                self.assertEqual(proc_stat.read_text().split(") ", 1)[1].split()[0], "Z")

    def test_deepx_calls_explicit_production_compiler(self):
        @dataclass
        class Result:
            ok: bool = True
            status: str = "ok"
            returncode: int = 0
            dxnn_path: str = ""

        calls = []
        def fake_build(**kwargs):
            calls.append(kwargs)
            output = kwargs["output_dir"]
            output.mkdir()
            artifact = output / "compiled.dxnn"
            artifact.write_bytes(b"test-double-output")
            return Result(dxnn_path=str(artifact))
        compiler = types.ModuleType("onnx_splitpoint_tool.deepx.compiler")
        compiler.compile_dxnn = fake_build
        config_module = types.ModuleType("onnx_splitpoint_tool.deepx.config")
        config_module.image_model_dxcom_config = lambda **kwargs: kwargs
        config_module.write_dxcom_config = lambda config, path: path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            modules = {module.__name__: module for module in (compiler, config_module)}
            with patch.dict(sys.modules, modules), patch.object(
                    smoke, "make_fixture", return_value=(root / "fixture.onnx", root / "calibration")):
                row = smoke.compile_one("deepx", root,
                                        {"root": "/readonly/dx", "venv": "/readonly/dx/venv", "overlay": "/readonly/overlay"}, 45)
            self.assertEqual(row["status"], "PASS")
        self.assertEqual(calls[0]["compiler_root"], "/readonly/dx")
        self.assertEqual(calls[0]["compiler_venv"], "/readonly/dx/venv")
        self.assertEqual(calls[0]["compiler_overlay"], "/readonly/overlay")
        self.assertEqual(calls[0]["opt_level"], 0)
        self.assertEqual(calls[0]["timeout_s"], 45)


if __name__ == "__main__":
    unittest.main()
