# Device concurrency, latency, INT8 and batch references

Additional measurements next to the native split evaluation. They answer:

- What do GPU (TensorRT) and accelerator deliver when each runs a complete model at the same time
  ("parallel full"), compared with the best split?
- How much do the two slow each other down (shared memory, host CPU)?
- Per-request latency, a TensorRT INT8 reference, and batch sizes above 1.

## Vendor-tool benchmark

`scripts/device_concurrency_benchmark.py` (logic in `onnx_splitpoint_tool/device_concurrency.py`) runs
`trtexec` and `hailortcli run2` on the Jetson over ssh: each device alone, both in parallel (two passes:
each device measured while the other runs continuously), split parts, INT8 and batch engines.
Energy windows are marked in a u.RECS Control session when `service_url` and `rig` are set.

```
python scripts/device_concurrency_benchmark.py --config config.json --out <dir> --reps 3 \
    --scenarios trt_full_fp16 acc_full pair_full_fp16 trt_part2 acc_part1 pair_split
```

The configuration format is in the script's `--help`. Results: `<dir>/results.jsonl`, raw logs in
`<dir>/raw/`. Vendor tools leave out host pre- and postprocessing; numbers are therefore not comparable
with the native runs. For comparisons with the thesis tables, replay the native full runners
(`native_trt_full_completed_hotloop.py`, `smoke_hailo10_hef_runner.py`) with their sealed arguments
alone and at the same time.

## TensorRT INT8 reference

`scripts/trt_int8_qdq_reference.py`:

- `quantize`: post-training static quantization into QDQ (symmetric INT8, per-channel weights,
  Conv/Gemm/MatMul, percentile calibration). Calibration is fed in chunks of four images; the
  onnxruntime histogram calibrator otherwise keeps every activation of every image (a YOLO model with
  256 images used more than 50 GB of RAM). Run it under a memory limit, e.g.
  `systemd-run --user -p MemoryMax=16G -p MemorySwapMax=0 ...`.
- `evaluate`: FP32 against QDQ on the same images (top-1, or COCO AP with pycocotools). Providers
  `cpu-sim` (exact float simulation of QDQ), `cuda`, `trt`. A provider that fails to start is an
  error, never a silent CPU fallback. `--preds-only` writes predictions (e.g. on the Jetson without
  pycocotools); `score --preds` evaluates them on the host.

Fixes needed before `trtexec --int8 --fp16` on TensorRT 10.3:

- `scripts/qdq_add_conv_kernel_shape.py <model.onnx>...`: adds `kernel_shape` to Conv nodes whose
  weights come from DequantizeLinear (otherwise `checkSpatialDims` fails). Numerics unchanged.
- `scripts/qdq_unquantize_grouped_conv.py <in> <out>`: grouped Conv nodes (RegNetX) get FP32 weights
  and no input Q/DQ; TensorRT 10.3 has no INT8 implementation for them, they then run in FP16.

## Notes from the Hailo-10 measurements (December 2026)

- Hailo throughput over the native runner dropped by up to 30 % after vendor-tool runs and engine
  builds on the same boot; a power cycle of the Jetson restored it. Restart the Jetson before native
  measurements.
- GPU and Hailo-10 slowed each other down by at most a few percent.
