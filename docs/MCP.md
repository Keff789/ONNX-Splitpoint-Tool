# MCP server

`onnx_splitpoint_tool.mcp` is a Model Context Protocol server (stdio, standard library only).
An agent can then read the hardware setups and EvaluationRuns, and can start and stop energy
measurements, platform power changes and runs. Every action goes through the tool's existing
command lines, locks and interlocks.

## Start and registration

Use the Python environment the tool runs with (the one with `onnx`, `jsonschema`, ...):

```bash
cd /path/to/ONNX-Splitpoint-Tool
claude mcp add onnx-splitpoint -- "$PWD/.venv/bin/python" -m onnx_splitpoint_tool.mcp
```

Options:

| Option | Default |
|---|---|
| `--registry` | `~/.onnx_splitpoint_tool/hardware_setups.yaml` |
| `--runs-root` | `<working dir>/EvaluationRuns` |
| `--jobs-root` | `~/.onnx_splitpoint_tool/mcp_jobs` (also via `ONNX_SPLITPOINT_MCP_JOBS`) |
| `--log-level` | `INFO` (stderr; stdout carries only protocol messages) |

## Tools

### Reading

These tools answer directly and change nothing (`readOnlyHint`).

| Tool | What it does |
|---|---|
| `list_setups` | Setups of the registry: accelerator, Jetson host, u.RECS address, energy backend/rig, pinned service calibration, M.2 idle and FS scale. |
| `platform_status` | One bounded probe of a setup: u.RECS ping, Jetson SSH, accelerator present. |
| `check_energy` | `check_energy_environment` for a setup: collector, `power_calculations`, u.RECS Control service, rig and calibration. |
| `list_profiles` | Evaluation profiles. |
| `list_runs` / `get_run` | EvaluationRuns and their status from `run_manifest.json`: technical/quality/scientific status, completion counts, stages, warnings. |
| `list_jobs` / `get_job` | Jobs started over MCP. `get_job` returns the state and log tail. Once a job has finished it also returns the result: the measurement summary, the platform result, or the run status. |

### Controlling

Each of these tools starts a job and returns its id at once.

| Tool | Command it runs |
|---|---|
| `set_jetson` | `platform_power_cli --registry … set-jetson <setup> on\|off` (graceful shutdown before the rail is cut) |
| `calibrate_m2_idle` | `platform_power_cli … calibrate-m2-idle <setup>` (saves `accelerator_idle_w` with its evidence) |
| `measure_energy` | `scripts/energy_measurement_cli.py measure --hardware-setups-file …`. Results go to `<working dir>/EnergyMeasurements/MCP/<setup>/<run_id>`. |
| `start_campaign` | `workflow.run_evaluation --profile-driven --profile … --out …` (the GUI's start path). With `resume=true` and a `run_id` it continues that run. |
| `cancel_job` | SIGTERM to the job's command: runs and measurements cancel cooperatively. |

## Jobs

A job is a wrapper process in its own session (`python -m onnx_splitpoint_tool.mcp.jobs run <dir>`).
It starts the command, waits for it and writes `result.json`. The job therefore keeps running when
the MCP connection or the client ends; `get_job` finds it again from any later session.

Files in `<jobs root>/<job id>/`:

- `job.json`: command, metadata, and the wrapper's PID with its start time
- `stdout.log`, `stderr.log`
- `result.json`

States:

| State | Meaning |
|---|---|
| `starting`, `running` | |
| `cancelling` | SIGTERM sent, the command is still ending |
| `succeeded` | exit code 0 |
| `failed` | exit code other than 0 |
| `cancelled` | ended after a cancel request |
| `lost` | the wrapper is gone without a result, e.g. after a reboot |

## Safety

- No force options are offered: no force builds, no `--force-active-workflow`, no forced stages.
  Builds follow the profile's build policy.
- At most one running MCP job per setup, and at most one MCP campaign at a time.
- The tool's own locks still decide on top of that. For example, an EvaluationRun holds the
  platform interlock, so platform power control fails while it runs.
- `measure_energy` runs `command` on this computer. Work on a Jetson goes through
  `ssh nx@<jetson> '…'`, as in the tool's own measurement commands.
- `cancel_job` sends SIGTERM only to the job's command, not to its whole process group. The command
  cleans up its own children (remote leases, collectors).
