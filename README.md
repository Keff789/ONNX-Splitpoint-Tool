# ONNX Splitpoint Tool v2.95.5

The ONNX Splitpoint Tool analyses neural-network graphs, selects and exports
split candidates, builds accelerator artifacts, executes Generic and Native
pipelines, and produces validation, performance, energy and scientific reports
for heterogeneous edge-AI systems (Jetson Orin NX with Hailo8, Hailo10H, DeepX M1
and TensorRT, controlled from an x86 Linux host over SSH).

- Changes per release: [CHANGELOG.md](CHANGELOG.md)
- Versioning policy and the 3.0 gate: [docs/VERSIONING.md](docs/VERSIONING.md)
- Documentation index: [docs/README.md](docs/README.md)

Release notes, test guides and build reports of earlier versions are no longer
kept in the source tree. They remain in the git history; the tag
`archive/pre-cleanup-v2.95.5` marks the last commit that still contained them.

## Installation

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[runtime,test]"
```

Optional extras: `coco` (pycocotools), `datasets` (kaggle), `final-datasets`.

## Analyse a model (CLI)

```bash
python analyse_and_split.py --help
```

## Start the GUI

From the source tree:

```bash
./start_gui.sh
```

Alternative entry points:

```bash
python analyse_and_split_gui.py
onnx-splitpoint-gui
```

The two main GUI modes are:

1. **Analyze & Split** — load one ONNX model, inspect split candidates and
   compatibility, and export selected partitions.
2. **Evaluation Workflow** — load an Evaluation Profile, run the campaign,
   observe the Jobs tree, and open the Results Bundle.

## Evaluation Workflow CLI

```bash
python -m onnx_splitpoint_tool.workflow.run_evaluation \
  --profile smoke_regression_v1 \
  --models-root "$HOME/Models" \
  --out "$HOME/Models/EvaluationRuns" \
  --execution-mode generate_and_run
```

Equivalent wrapper:

```bash
python scripts/run_evaluation_workflow.py \
  --profile smoke_regression_v1 \
  --out "$HOME/Models/EvaluationRuns"
```

## Fresh Standard hardware run

The automated acceptance entry point delegates exactly once to the normal
`EvaluationWorkflowRunner`:

```bash
PY=/path/to/existing/.venv/bin/python \
  bash scripts/run_fresh_standard_workflow.sh \
    --profile '/path/to/ResNet&Yolo26s&yolo7.yaml' \
    --out "$HOME/Models/EvaluationRuns"
```

It resolves the same frozen Standard snapshot as the GUI and refuses Resume,
partial stages, imported results, disabled benchmarks, disabled remotes, or a
non-Standard profile before a run directory is created. `--only-model
yolo26s` is available for a real-path canary; omit it for the complete profile.
Use `--plan` for a hardware-free command preview.

## Final Quality hardware run

Final Quality uses the ordinary Evaluation Workflow, not the strict campaign
bootstrap. In **Evaluation Workflow → Profil erstellen/bearbeiten…**, select
run mode `final`, select the intended models and logical hardware profiles,
and choose the Native/Energy switches explicitly. Save the profile with
**Speichern & verwenden**, verify the effective plan, then start it from the
GUI or with the saved profile path:

```bash
python scripts/run_evaluation_workflow.py \
  --profile /path/to/final_quality_profile.yaml \
  --out "$HOME/Models/EvaluationRuns" \
  --execution-mode generate_and_run
```

The legacy CLI profile alias named `final` and the strict
`thesis_final_*` templates are separate profile inputs; they are not a
substitute for selecting the central `final` run mode in a saved Evaluation
Profile.

The current detached seven-model launcher admits a run only after both retained
hardware evidence roots pass fresh read-only verification:

```bash
bash scripts/run_v27915_seven_model_long_overnight.sh \
  --yolov7-claim-output /absolute/path/to/yolov7/evidence \
  --yolo11-r8b-output /absolute/path/to/yolo11/r8b/output \
  --preflight-only
```

Removing either option, using diagnostic one-image YOLOv7 evidence, or failing
any of the 32 strict parity items blocks the broad launch.

This retained seven-model profile is deliberately a **Generic screening
diagnostic**: `native_enabled: false` and `energy_enabled: false`. Its launcher
must not be used or described as the final Native/Energy campaign. The final
energy profile is prepared only after the retained v2.79.19 Full-System input
calibration smoke, the three setup-specific M.2 idle-power recalibrations, the
v2.79.21 final-selection cache preflight and a bounded EvaluationRun validation have passed.

## Safe local acceptance

Do not paste `set -euo pipefail` or an `exit` into an interactive SSH shell.
Run the supplied child script instead:

```bash
if bash scripts/run_local_acceptance.sh; then
  printf '%s\n' "PASS: local acceptance completed."
else
  rc=$?
  printf 'FAIL: local acceptance stopped (rc=%s).\n' "$rc" >&2
fi
```

The script:

- guards against accidental `source` use before changing shell options;
- verifies the current release/build identity and inherited bounded contracts;
- verifies the shipped source manifest read-only;
- runs the focused replay, identity, endpoint-ledger, Quality-projection,
  pipeline-repair and scheduler regressions plus lightweight syntax checks;
- does not create a build report, test report or release archive;
- skips all hardware work, Resume, and Standard/Final-Quality execution; the
  separate workflows above are the hardware entry points.

## Main EvaluationRun artifacts

```text
EvaluationRuns/<run_id>/
  profile.yaml
  run_manifest.json
  artifact_index.json
  evaluation_workflow.log
  jobs/
  models/<model_id>/
    analysis/
    benchmark_set/
    benchmark_results/
    validation/
    hardware/
  reports/
    native_energy_measurements/
      stages/native_energy/stage_result.json
      checkpoints/native_energy/journal.json
      checkpoints/native_energy/rows/*.json
    scientific/
      scientific_report.json
      scientific_report.md
      campaign_readiness.csv
      task_quality.csv
      performance_results.csv
      energy_results.csv
      thesis_tables/*.tex
      figures/*.{pdf,png}
  stages/run_native_producers/
    native_performance/stage_result.json
    native_performance/stage_snapshot.json
    native_coordinator/stage_result.json
```


## Documentation

- [Quick start](docs/QUICKSTART.md)
- [Evaluation profiles](docs/EVALUATION_PROFILES.md)
- [Evaluation workflow](docs/EVALUATION_WORKFLOW.md)
- [Validation datasets](docs/VALIDATION_DATASETS.md)
- [Model preparation](docs/MODEL_PREPARATION.md)
- [Artifacts and postprocessing contract](docs/ARTIFACTS_AND_POSTPROCESSING_CONTRACT.md)
- [Native producer EvaluationRun usage](docs/NATIVE_PRODUCER_EVALRUN_USAGE.md)
- [Native boundary validator](docs/NATIVE_BOUNDARY_INTERFACE_VALIDATOR.md)
- [Native HailoRT/TensorRT fast path](docs/NATIVE_HAILORT_TRT_FIFO_FASTPATH.md)
- [Native three-stage model](docs/NATIVE_THREE_STAGE.md)
- [Platform power control](docs/PLATFORM_POWER_CONTROL.md)
- [Energy window method validation](docs/ENERGY_WINDOW_METHOD_VALIDATION.md)
- [Hold-out adapter protocol](docs/HOLDOUT_ADAPTER_PROTOCOL.md)
- [Clean release policy](docs/CLEAN_RELEASE.md)

## Tests

```bash
python -m pytest -q tests
```

Tests run with an isolated home directory (`tests/conftest.py`). GUI tests need
tkinter.

GitHub Actions runs `tests.yml` on GitHub-hosted runners for pull requests and pushes to `main`.
`toolchains.yml` checks the suite and installed compilers on Smartmirror2 for pushes to `main` and manual runs on `main`.
To run the local CUDA diagnostic, select **Actions → SM2 toolchains → Run workflow**, choose `main`, and enable `hardware`.
If a campaign holds the production lock, the workflow reports the diagnostic as skipped.
