"""Detached jobs of the MCP server.

Every state-changing MCP tool runs one of the tool's existing command lines
(``platform_power_cli``, ``scripts/energy_measurement_cli.py``,
``workflow.run_evaluation``) as a job: a wrapper process in its own session
starts the command, waits for it and records the exit code.  Jobs therefore
survive the end of the MCP connection, and the tool's own locks, interlocks and
cancellation paths stay in charge.

Cancelling sends SIGTERM to the wrapper, which forwards SIGTERM to the command
only (not to its process group): ``run_evaluation`` and the measurement chain
turn SIGTERM into their cooperative cancellation and clean up their own
children.

Layout of a job directory ``<root>/<job_id>/``::

    job.json      id, kind, argv, cwd, meta, created_at, wrapper pid + start ticks
    stdout.log    stdout of the command
    stderr.log    stderr of the command (progress lines of the CLIs)
    result.json   returncode, finished_at, cancel_requested (written at exit)
"""
from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
JOBS_ENV = "ONNX_SPLITPOINT_MCP_JOBS"


def default_jobs_root() -> Path:
    override = os.environ.get(JOBS_ENV, "").strip()
    return Path(override).expanduser() if override else Path.home() / ".onnx_splitpoint_tool" / "mcp_jobs"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def process_start_ticks(pid: int) -> int | None:
    """Start time of a process in clock ticks since boot (Linux), None if it does not exist."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    try:
        # comm may contain spaces and parentheses; the fields after the last ')' are fixed.
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (IndexError, ValueError):
        return None


def child_env() -> dict[str, str]:
    """Environment for job commands: the repository importable without installation."""
    env = dict(os.environ)
    paths = [str(REPO_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


class JobError(ValueError):
    """Refused job operation (unknown job, conflicting job, ...)."""


class JobStore:
    def __init__(self, root: str | Path | None = None, *, python: str | None = None) -> None:
        self.root = Path(root).expanduser() if root else default_jobs_root()
        self.python = python or sys.executable

    # ---------- start ----------
    def start(
        self,
        kind: str,
        argv: Sequence[str],
        *,
        cwd: str | Path | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not argv:
            raise JobError("empty command")
        self.root.mkdir(parents=True, exist_ok=True)
        job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        job_dir = self.root / job_id
        job_dir.mkdir()
        record: dict[str, Any] = {
            "schema": "onnx-splitpoint/mcp-job",
            "schema_version": 1,
            "id": job_id,
            "kind": kind,
            "argv": [str(a) for a in argv],
            "cwd": str(Path(cwd or REPO_ROOT)),
            "meta": dict(meta or {}),
            "created_at": _now(),
        }
        _write_json(job_dir / "job.json", record)
        with open(job_dir / "wrapper.log", "ab") as wrapper_log:
            proc = subprocess.Popen(
                [self.python, "-m", "onnx_splitpoint_tool.mcp.jobs", "run", str(job_dir)],
                cwd=str(REPO_ROOT),
                env=child_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=wrapper_log,
                start_new_session=True,
                close_fds=True,
            )
        record["pid"] = proc.pid
        record["pid_start_ticks"] = process_start_ticks(proc.pid)
        _write_json(job_dir / "job.json", record)
        return self.get(job_id)

    # ---------- read ----------
    def _dir(self, job_id: str) -> Path:
        name = str(job_id or "").strip()
        if not name or "/" in name or name.startswith("."):
            raise JobError(f"invalid job id {job_id!r}")
        path = self.root / name
        if not (path / "job.json").is_file():
            raise JobError(f"unknown job {job_id!r}")
        return path

    def _alive(self, record: Mapping[str, Any]) -> bool:
        pid = record.get("pid")
        if not isinstance(pid, int):
            return False
        ticks = process_start_ticks(pid)
        return ticks is not None and ticks == record.get("pid_start_ticks")

    def get(self, job_id: str) -> dict[str, Any]:
        job_dir = self._dir(job_id)
        record = _read_json(job_dir / "job.json") or {}
        result = _read_json(job_dir / "result.json")
        if result is not None:
            rc = result.get("returncode")
            if result.get("cancel_requested"):
                state = "cancelled"
            elif rc == 0:
                state = "succeeded"
            else:
                state = "failed"
        elif self._alive(record):
            state = "cancelling" if (job_dir / "cancel_requested").exists() else "running"
        elif record.get("pid") is None:
            state = "starting"
        else:
            state = "lost"          # wrapper gone without result (machine restart, SIGKILL)
        out = dict(record)
        out["state"] = state
        out["result"] = result
        out["dir"] = str(job_dir)
        return out

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        dirs = sorted(
            (p for p in self.root.iterdir() if (p / "job.json").is_file()),
            key=lambda p: (p / "job.json").stat().st_mtime,
            reverse=True,
        )
        return [self.get(p.name) for p in dirs[: max(1, int(limit))]]

    def active(self, predicate: Callable[[Mapping[str, Any]], bool] | None = None) -> list[dict[str, Any]]:
        out = []
        for job in self.list(limit=200):
            if job["state"] in ("starting", "running", "cancelling") and (predicate is None or predicate(job)):
                out.append(job)
        return out

    def tail(self, job_id: str, stream: str = "stderr", lines: int = 40) -> list[str]:
        if stream not in ("stdout", "stderr"):
            raise JobError("stream must be stdout or stderr")
        path = self._dir(job_id) / f"{stream}.log"
        try:
            with open(path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 256 * 1024))
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return []
        return text.splitlines()[-max(1, int(lines)):]

    def stdout_text(self, job_id: str, limit_bytes: int = 32 * 1024 * 1024) -> str:
        path = self._dir(job_id) / "stdout.log"
        try:
            with open(path, "rb") as handle:
                return handle.read(limit_bytes).decode("utf-8", errors="replace")
        except OSError:
            return ""

    # ---------- cancel ----------
    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job["state"] not in ("running", "cancelling"):
            raise JobError(f"job {job_id} is {job['state']}, nothing to cancel")
        (Path(job["dir"]) / "cancel_requested").write_text(_now() + "\n", encoding="utf-8")
        os.kill(int(job["pid"]), signal.SIGTERM)
        return self.get(job_id)


# ---------- wrapper process ----------
def run_job(job_dir: str | Path) -> int:
    job_dir = Path(job_dir)
    record = _read_json(job_dir / "job.json")
    if record is None:
        return 2
    cancel = {"requested": False}
    child: dict[str, subprocess.Popen] = {}

    def _forward(_signum: int, _frame: Any) -> None:
        cancel["requested"] = True
        proc = child.get("proc")
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, _forward)
    signal.signal(signal.SIGINT, _forward)
    started = _now()
    with open(job_dir / "stdout.log", "ab") as out, open(job_dir / "stderr.log", "ab") as err:
        try:
            proc = subprocess.Popen(
                record["argv"], cwd=record.get("cwd") or None, env=child_env(),
                stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            )
        except OSError as exc:
            err.write(f"could not start: {exc}\n".encode())
            _write_json(job_dir / "result.json", {"returncode": 127, "started_at": started,
                                                  "finished_at": _now(), "cancel_requested": False})
            return 127
        child["proc"] = proc
        if cancel["requested"]:          # SIGTERM arrived before the child existed
            proc.send_signal(signal.SIGTERM)
        while True:
            try:
                rc = proc.wait()
                break
            except InterruptedError:     # pragma: no cover - PEP 475 retries wait() itself
                continue
    cancelled = cancel["requested"] or (job_dir / "cancel_requested").exists()
    _write_json(job_dir / "result.json", {"returncode": rc, "child_pid": proc.pid, "started_at": started,
                                          "finished_at": _now(), "cancel_requested": cancelled})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "run":
        return run_job(args[1])
    print("usage: python -m onnx_splitpoint_tool.mcp.jobs run <job_dir>", file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
