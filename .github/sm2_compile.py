"""Bounded local compiler E2E checks for the isolated Smartmirror2 runner.

Run with the CI Python, not a vendor Python. Vendor environments are explicit,
read-only mounts; no installation, remote execution, or accelerator inference
is performed. Every PASS requires a newly compiled, nonempty local artifact.
TensorRT availability is reported without invoking it. A detected installation
blocks until a compiler smoke using the shared hardware interlock is added.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import pwd
import shutil
import signal
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # Explicit bootstrap also works with python -I.
BACKENDS = ("hailo8", "hailo10h", "deepx")
SHAPE = [1, 3, 32, 32]
CALIBRATION_COUNT = 8


class Cancelled(RuntimeError):
    pass


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def fresh_output(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute() or path.resolve() != path or any(c.isspace() for c in str(path)):
        raise ValueError("output directory must be absolute, without symlinks or whitespace")
    if path == REPO or REPO in path.parents:
        raise ValueError("compiler outputs must be outside the source checkout")
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("compiler output directory must be empty; existing artifacts are not E2E evidence")
    return path


def configured_path(name: str, default: str) -> Path:
    raw = os.environ.get(name, default)
    path = Path(raw)
    if not raw or not path.is_absolute() or any(c in raw for c in "\r\n\0"):
        raise ValueError(f"{name} must be an explicit absolute local path")
    return path


def toolchains() -> dict:
    dx_root = configured_path("SM2_DEEPX_ROOT", "/srv/sm2-toolchains/deepx")
    return {
        "hailo8": {"venv": str(configured_path("SM2_HAILO8_VENV", "/srv/sm2-toolchains/hailo8"))},
        "hailo10h": {"venv": str(configured_path("SM2_HAILO10_VENV", "/srv/sm2-toolchains/hailo10"))},
        "deepx": {
            "root": str(dx_root),
            "venv": str(configured_path("SM2_DEEPX_VENV", str(dx_root / "dx-compiler/venv-dx-compiler-local"))),
            "overlay": str(configured_path("SM2_DEEPX_OVERLAY", os.environ["SM2_DEEPX_OVERLAY"]))
            if os.environ.get("SM2_DEEPX_OVERLAY") else "",
        },
    }


def check_toolchain(backend: str, config: dict) -> None:
    venv = Path(config["venv"])
    python = venv / "bin/python"
    if not python.is_file() or not os.access(python, os.X_OK) or not (venv / "bin/activate").is_file():
        raise ValueError(f"{backend}: compiler venv unavailable: {venv}")
    if backend.startswith("hailo"):
        found = list(venv.glob("lib/python*/site-packages/hailo_sdk_client/__init__.py"))
    else:
        if not Path(config["root"]).is_dir():
            raise ValueError("DeepX compiler root unavailable")
        found = list(venv.glob("lib/python*/site-packages/dx_com*.so"))
        found += list(venv.glob("lib/python*/site-packages/dx_com/__init__.py"))
        if not any((venv / "bin" / name).is_file() for name in ("dxcom", "dx_com")):
            raise ValueError("DeepX dxcom console entry point unavailable")
    if not found:
        raise ValueError(f"{backend}: vendor compiler package absent from selected venv")


def isolated_environment(root: Path) -> dict[str, str]:
    # Do not forward Actions tokens, SSH agents, user profiles, or unrelated
    # compiler overrides into a vendor process. Systemd provides the filesystem
    # and network boundary; this function scopes framework writable state.
    # DFC records USER while compiling. Resolve the service identity from the
    # effective UID so a caller cannot supply a different account name.
    user = pwd.getpwuid(os.geteuid()).pw_name
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
           "USER": user, "LOGNAME": user}
    directories = {
        "HOME": "home", "XDG_CONFIG_HOME": "config", "XDG_CACHE_HOME": "cache",
        "XDG_DATA_HOME": "data", "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
        "MPLCONFIGDIR": "matplotlib", "NUMBA_CACHE_DIR": "numba", "TORCH_HOME": "torch",
        "CUDA_CACHE_PATH": "cuda", "KERAS_HOME": "keras", "HF_HOME": "huggingface",
        "ONNX_SPLITPOINT_TOOL_ROOT": "tool", "ONNX_SPLITPOINT_ARTIFACT_STORE_ROOT": "artifact-store",
        "ONNX_SPLITPOINT_BUILD_EVIDENCE_ROOT": "build-evidence",
    }
    for key, name in directories.items():
        directory = root / "state" / name
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "MPLBACKEND": "Agg",
        "CUDA_VISIBLE_DEVICES": "-1",
        "ONNX_SPLITPOINT_HAILO_COMPUTE": "cpu", "ONNX_SPLITPOINT_HAILO_ALLOW_GPU": "0",
        "ONNX_SPLITPOINT_HAILO_CACHE_ENABLED": "0", "ONNX_SPLITPOINT_ARTIFACT_STORE_ENABLED": "0",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
        "TF_CPP_MIN_LOG_LEVEL": "2", "PIP_NO_INDEX": "1", "HF_HUB_OFFLINE": "1",
    })
    return env


def make_fixture(root: Path) -> tuple[Path, Path]:
    # The existing ORT provider fixture starts GPU sessions and exposes Conv
    # weights as a second input; the existing Hailo publication pytest fixture
    # installs a fake SDK. Real image compiler loaders need one image input,
    # initializer weights and no synthetic vendor adapter, hence this small
    # graph follows their Conv fixture without invoking those test harnesses.
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from PIL import Image

    rng = np.random.default_rng(20261202)
    nodes, initializers = [], []
    previous = "images"
    for index, (channels_in, kernel) in enumerate(((3, 3), (8, 1))):
        prefix = f"conv{index + 1}"
        weights = rng.uniform(-0.15, 0.15, (8, channels_in, kernel, kernel)).astype(np.float32)
        initializers.extend([
            numpy_helper.from_array(weights, prefix + "_weight"),
            numpy_helper.from_array(np.full(8, 0.1, dtype=np.float32), prefix + "_bias"),
        ])
        conv_out, relu_out = prefix + "_out", "features" if index == 1 else "relu1_out"
        pad = kernel // 2
        nodes.append(helper.make_node("Conv", [previous, prefix + "_weight", prefix + "_bias"],
                                      [conv_out], name=prefix, kernel_shape=[kernel, kernel],
                                      pads=[pad] * 4, strides=[1, 1]))
        nodes.append(helper.make_node("Relu", [conv_out], [relu_out], name=f"relu{index + 1}"))
        previous = relu_out
    graph = helper.make_graph(nodes, "sm2_compile_fixture",
                              [helper.make_tensor_value_info("images", TensorProto.FLOAT, SHAPE)],
                              [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 8, 32, 32])],
                              initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    model_path = root / "fixture.onnx"
    onnx.save(model, model_path)
    calibration = root / "calibration"
    calibration.mkdir()
    for index in range(CALIBRATION_COUNT):
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(image).save(calibration / f"sample_{index:02}.png")
    return model_path, calibration


def verified_artifact(raw: str, root: Path, suffix: str) -> dict:
    path = Path(raw)
    if not raw or not path.is_absolute() or path.suffix != suffix:
        raise ValueError(f"compiler did not report a {suffix} artifact")
    resolved = path.resolve()
    # The Hailo publisher atomically switches a symlink to its compiled generation.
    if root not in path.parents or root not in resolved.parents or not resolved.is_file() or resolved.stat().st_size <= 0:
        raise ValueError("compiler artifact is empty, missing, or outside this fresh job")
    return {"artifact": str(resolved), "artifact_bytes": resolved.stat().st_size}


def compile_one(backend: str, root: Path, config: dict, timeout: int) -> dict:
    if backend not in BACKENDS:
        raise ValueError(f"unsupported CPU compiler backend: {backend}")
    model, calibration = make_fixture(root)
    output = root / "build"
    if backend.startswith("hailo"):
        from onnx_splitpoint_tool.hailo_backend import hailo_build_hef_via_venv
        result = hailo_build_hef_via_venv(
            model, hw_arch=backend, net_name="sm2_compile_fixture", outdir=output,
            net_input_shapes={"images": SHAPE}, task="classification", opt_level=0,
            calib_dir=calibration, calib_count=CALIBRATION_COUNT, calib_batch_size=1,
            force=False, publish_artifacts=False, compute_device="cpu",
            venv_activate=str(Path(config["venv"]) / "bin/activate"), timeout_s=timeout,
            on_log=lambda stream, line: print(f"[{stream}] {line}", flush=True),
        )
        details = asdict(result)
        if not result.ok or result.skipped or (result.calib_info or {}).get("cache_hit"):
            raise RuntimeError(f"Hailo compiler did not complete: {details}")
        artifact = verified_artifact(str(result.hef_path or ""), root, ".hef")
    elif backend == "deepx":
        from onnx_splitpoint_tool.deepx.compiler import compile_dxnn
        from onnx_splitpoint_tool.deepx.config import image_model_dxcom_config, write_dxcom_config
        cfg = image_model_dxcom_config(task="classification", input_name="images", input_shape=SHAPE,
                                       calibration_dir=calibration, calibration_num=CALIBRATION_COUNT)
        config_path = write_dxcom_config(cfg, root / "dxcom_config.json")
        result = compile_dxnn(
            onnx_path=model, config_path=config_path, output_dir=output,
            compiler_root=config["root"], compiler_venv=config["venv"],
            compiler_overlay=config.get("overlay") or None,
            build_config={"cache_dir": str(root / "state" / "cache")},
            opt_level=0, timeout_s=timeout,
        )
        details = asdict(result)
        if not result.ok or result.status != "ok" or result.returncode != 0:
            raise RuntimeError(f"DeepX compiler did not complete: {details}")
        artifact = verified_artifact(result.dxnn_path, root, ".dxnn")
    write_json(root / "build_result.json", details)
    return {"backend": backend, "status": "PASS", "required": True, **artifact}


def worker(args: argparse.Namespace) -> int:
    root = Path(args.output_dir)
    config = json.loads((root / "toolchain.json").read_text())
    started = time.monotonic()
    try:
        check_toolchain(args.worker, config)
        row = compile_one(args.worker, root, config, args.timeout_seconds)
    except Exception as exc:
        row = {"backend": args.worker, "status": "FAIL", "required": True,
               "reason": f"{type(exc).__name__}: {exc}"}
    row["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_json(root / "result.json", row)
    return 0 if row["status"] == "PASS" else 1


def supervised(backend: str, root: Path, config: dict, timeout: int) -> dict:
    from onnx_splitpoint_tool.process_control import ProcessTreeRegistry, require_nested_session_cancellation

    require_nested_session_cancellation()
    root.mkdir()
    write_json(root / "toolchain.json", config)
    env = isolated_environment(root)
    registry = ProcessTreeRegistry()
    row = {"backend": backend, "status": "FAIL", "required": True}
    proc = None
    try:
        with (root / "compile.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                     "--worker", backend, "--output-dir", str(root),
                                     "--timeout-seconds", str(timeout)],
                                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            registry.register(proc, label=f"sm2-compile-{backend}")
            try:
                # Includes interpreter imports, fixture generation and compiler
                # preflights, not only the vendor invocation's own timeout.
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                registry.terminate_all(grace_s=2.0)
                row["reason"] = f"whole compiler check exceeded {timeout}s"
            else:
                result_file = root / "result.json"
                if result_file.is_file():
                    row = json.loads(result_file.read_text())
                row.update(backend=backend, required=True)
                if returncode != 0 or row.get("status") != "PASS":
                    row.update(status="FAIL", required=True)
                    row.setdefault("reason", f"compiler worker exited {returncode} without PASS evidence")
                else:
                    # Check the final evidence again in the supervising process.
                    suffix = {"hailo8": ".hef", "hailo10h": ".hef", "deepx": ".dxnn"}[backend]
                    row.update(verified_artifact(row.get("artifact", ""), root, suffix))
    finally:
        # Nested vendor sessions are tracked by the normal product registry.
        # Never kill unrelated system jobs or assume root exit proves cleanup.
        if registry.has_owned_processes():
            registry.terminate_all(grace_s=2.0)
        if proc is not None:
            proc.wait(timeout=5)
            registry.unregister(proc)
        registry.assert_quiescent(require_nested_session_safety=True)
    write_json(root / "result.json", row)
    return row


def tensorrt_availability() -> dict:
    configured = os.environ.get("SM2_TENSORRT_TRTEXEC")
    candidates = [configured] if configured else [shutil.which("trtexec"),
                  "/usr/src/tensorrt/bin/trtexec", "/usr/local/tensorrt/bin/trtexec", "/opt/tensorrt/bin/trtexec"]
    installed = next((str(path) for raw in candidates if raw and (path := Path(raw)).is_absolute()
                      and path.is_file() and os.access(path, os.X_OK)), None)
    if installed:
        return {"backend": "tensorrt", "status": "FAIL", "required": True, "trtexec": installed,
                "reason": "local TensorRT detected; implement a bounded compiler smoke using the shared hardware interlock before enabling this toolchain"}
    if configured:
        return {"backend": "tensorrt", "status": "FAIL", "required": True,
                "reason": "SM2_TENSORRT_TRTEXEC does not select an executable absolute local path"}
    return {"backend": "tensorrt", "status": "NOT_AVAILABLE", "required": False,
            "reason": "no local trtexec found; TensorRT engines require a compatible local GPU/runtime"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 30 <= args.timeout_seconds <= 600:
        parser.error("--timeout-seconds must be between 30 and 600")
    if args.worker:
        return worker(args)
    try:
        output = fresh_output(args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"Compiler check cannot start: {exc}", file=sys.stderr)
        return 2
    rows = []
    configs = {}
    interrupted = False
    previous_handlers = {}
    def cancel(signum, frame):
        # A second signal must not interrupt owned-tree cleanup.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise Cancelled(f"compiler check interrupted by signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[sig] = signal.signal(sig, cancel)
    try:
        configs = toolchains()
        for backend in BACKENDS:
            try:
                check_toolchain(backend, configs[backend])
                row = supervised(backend, output / backend, configs[backend], args.timeout_seconds)
            except Cancelled:
                raise
            except Exception as exc:
                row = {"backend": backend, "status": "FAIL", "required": True,
                       "reason": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
            print(f"{backend}: {row['status']} {row.get('reason', row.get('artifact', ''))}", flush=True)
        rows.append(tensorrt_availability())
    except Cancelled as exc:
        interrupted = True
        rows.append({"backend": "supervisor", "status": "CANCELLED", "required": True, "reason": str(exc)})
    except Exception as exc:
        rows.append({"backend": "supervisor", "status": "FAIL", "required": True, "reason": f"{type(exc).__name__}: {exc}"})
    finally:
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)
        ok = not interrupted and all(row["status"] == "PASS" for row in rows if row["required"]) and len(rows) >= 4
        write_json(output / "results.json", {"ok": ok, "checks": rows, "toolchains": configs,
                                             "timeout_seconds_per_backend": args.timeout_seconds,
                                             "fixture": {"input_shape": SHAPE, "calibration_count": CALIBRATION_COUNT,
                                                         "purpose": "synthetic compiler E2E only; no quality or hardware inference claim"}})
    return 130 if interrupted else 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
