#!/usr/bin/env python3
"""TensorRT INT8 reference: calibrated QDQ model plus accuracy against the FP32 model.

``quantize``: post-training static quantization of a full ONNX model into QDQ format for TensorRT
(explicit quantization): symmetric INT8 activations and per-channel symmetric INT8 weights,
Conv/Gemm/MatMul only, percentile calibration (99.999 %) on real images with the tool's harness preprocessing.
TensorRT builds the INT8 engine from it with ``trtexec --onnx=<qdq> --int8 --fp16``.

``evaluate``: runs the FP32 and the QDQ model on the same images (onnxruntime; on the Jetson with
the TensorRT execution provider, otherwise CPU) and reports top-1 (classification) or COCO
AP@[.5:.95] and AP50 with pycocotools (detection, original image coordinates), plus the relative
loss as in the tool's quality gates: (reference - candidate) / reference.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLS_SHAPE = (1, 3, 224, 224)
DET_SHAPE = (1, 3, 640, 640)
CALIB_METHOD = "Percentile"


def task_of(model: str) -> str:
    return "detection" if "yolo" in model else "classification"


def harness(model: str, conf: float = 0.001):
    if task_of(model) == "classification":
        from onnx_splitpoint_tool.runners.harness.classification import ClassificationHarness
        return ClassificationHarness()
    from onnx_splitpoint_tool.runners.harness import yolo
    iou = 0.7 if "yolo26" in model else 0.65
    if model == yolo.YOLOV7_PAPER_MODEL_ID:
        # raw multiscale head (logits): decode with the registered contract of the approved FP32 source;
        # the QDQ model is derived from it and shares the head layout.
        # registered mAP-style policy: conf 0.001, IoU 0.65, max 100 detections
        contract = yolo.registered_yolov7_decoder_contract(
            model_id=model, model_sha256=yolo.YOLOV7_PAPER_ONNX_SHA256, activation_mode="logits",
            policy="upstream_sanity")
        return yolo.YoloHarness(conf_thresh=contract["nms_identity"]["confidence_threshold"],
                                iou_thresh=contract["nms_identity"]["iou_threshold"],
                                max_det=contract["nms_identity"]["max_detections"], model_id=model,
                                multiscale_activation_mode="logits", multiscale_decoder_contract=contract,
                                allow_diagnostic_yolov7_contract=True)
    return yolo.YoloHarness(conf_thresh=conf, iou_thresh=iou, max_det=300, model_id=model)


def make_input(h, model, image, input_name):
    shape = DET_SHAPE if task_of(model) == "detection" else CLS_SHAPE
    cfg = SimpleNamespace(image_path=str(image), sample_path=str(image), input_name=input_name,
                          input_shape=shape, input_scale="norm")
    return h.make_inputs(cfg)


# ---------- images ----------
def classification_samples(root: Path):
    man = json.loads((root / "manifest.json").read_text())
    return [(root / s["image"], int(s["label_id"])) for s in man["samples"]]


def detection_samples(root: Path, gt_file: Path):
    gt = {r["image_id"]: r["ground_truth"] for r in json.loads(gt_file.read_text())["records"]}
    return [(p, gt[p.name]) for p in sorted(root.glob("*.jpg")) if p.name in gt]


def split(samples, n_calib, n_eval, seed=20261214):
    """Disjoint calibration and evaluation images (fixed seed)."""
    s = list(samples)
    random.Random(seed).shuffle(s)
    return s[:n_calib], s[n_calib:n_calib + n_eval]


# ---------- quantize ----------
CALIB_CHUNK = 4  # images per histogram update; ORT's HistogramCalibrater otherwise keeps every activation of every image


def _chunk_histogram_calibration(chunk: int = CALIB_CHUNK):
    """Bound calibration RAM: feed ORT's histogram calibrator a few images at a time.

    HistogramCalibrater.collect_data keeps all intermediate outputs of all images until the end
    (YOLO at 640 px: several GB per image, 128 images exhausted 64 GB). Its HistogramCollector merges
    histograms incrementally, so calling collect_data once per chunk gives bounded memory.
    """
    from onnxruntime.quantization import calibrate as cal
    if getattr(cal.HistogramCalibrater.collect_data, "_chunked", False):
        return
    orig = cal.HistogramCalibrater.collect_data

    def collect_data(self, data_reader):
        while True:
            first = data_reader.get_next()
            if not first:
                return
            items = [first]
            while len(items) < chunk:
                nxt = data_reader.get_next()
                if not nxt:
                    break
                items.append(nxt)

            class _Chunk(cal.CalibrationDataReader):
                def __init__(self):
                    self.it = iter(items)

                def get_next(self):
                    return next(self.it, None)

            orig(self, _Chunk())
            if len(items) < chunk:
                return

    collect_data._chunked = True
    cal.HistogramCalibrater.collect_data = collect_data


def quantize(model: str, src: Path, dst: Path, images, input_name: str):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    h = harness(model)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(images)

        def get_next(self):
            nxt = next(self.it, None)
            return None if nxt is None else make_input(h, model, nxt[0], input_name)

    _chunk_histogram_calibration()
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    t0 = time.time()
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                    calibrate_method=getattr(CalibrationMethod, CALIB_METHOD),
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                   "QuantizeBias": False, "DedicatedQDQPair": False})
    pre.unlink(missing_ok=True)
    return {"calibration_images": len(images), "calibrate_method": CALIB_METHOD, "seconds": time.time() - t0}


# ---------- evaluate ----------
def _checked(sess, wanted: str):
    # ORT silently falls back to the CPU provider when an EP fails to initialise; refuse that.
    if sess.get_providers()[0] != wanted:
        raise SystemExit(f"provider {wanted} not active (got {sess.get_providers()})")
    return sess


def session(path: Path, provider: str, cache: Path | None = None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if provider == "trt":
        opts = {"trt_fp16_enable": True, "trt_int8_enable": True}
        if cache:
            opts.update(trt_engine_cache_enable=True, trt_engine_cache_path=str(cache))
        return _checked(ort.InferenceSession(str(path), so, providers=[("TensorrtExecutionProvider", opts),
                                                                        "CUDAExecutionProvider"]),
                        "TensorrtExecutionProvider")
    if provider == "cuda":
        return _checked(ort.InferenceSession(str(path), so, providers=["CUDAExecutionProvider"]),
                        "CUDAExecutionProvider")
    if provider == "cpu-sim":
        # QDQ as exact float simulation (no integer kernel fusion; x86 S8S8 kernels can saturate)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _deletterbox(dets, ow, oh, w=640, h=640):
    gain = min(w / ow, h / oh)
    nw, nh = int(round(ow * gain)), int(round(oh * gain))
    px, py = (w - nw) // 2, (h - nh) // 2
    out = []
    for d in dets:
        x1 = (float(d["x1"]) - px) / gain
        x2 = (float(d["x2"]) - px) / gain
        y1 = (float(d["y1"]) - py) / gain
        y2 = (float(d["y2"]) - py) / gain
        x1, x2 = max(0.0, min(ow, x1)), max(0.0, min(ow, x2))
        y1, y2 = max(0.0, min(oh, y1)), max(0.0, min(oh, y2))
        if x2 > x1 and y2 > y1:
            out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": float(d["score"]),
                        "class_id": int(d.get("class_id", d.get("cls", -1)))})
    return out


def predict(model, sess, h, samples, input_name):
    from PIL import Image
    preds = []
    for path, _ in samples:
        out = sess.run(None, make_input(h, model, path, input_name))
        names = [o.name for o in sess.get_outputs()]
        outputs = dict(zip(names, out))
        if task_of(model) == "classification":
            preds.append(int(np.argmax(np.squeeze(outputs[names[0]]))))
        else:
            res = h.postprocess(outputs, {"input_hw": (640, 640), "model_id": model})
            ow, oh = Image.open(path).size
            preds.append(_deletterbox(res.json["detections"], ow, oh))
    return preds


def coco_ap(samples, preds):
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt_ann, dt = [], []
    for i, ((_, gt), p) in enumerate(zip(samples, preds)):
        for g in gt:
            b = [g["x1"], g["y1"], g["x2"] - g["x1"], g["y2"] - g["y1"]]
            gt_ann.append(dict(id=len(gt_ann) + 1, image_id=i, category_id=int(g["class_id"]), bbox=b,
                               area=float(g.get("area", b[2] * b[3])), iscrowd=int(g.get("iscrowd", 0))))
        for d in p:
            dt.append(dict(image_id=i, category_id=int(d["class_id"]),
                           bbox=[d["x1"], d["y1"], d["x2"] - d["x1"], d["y2"] - d["y1"]], score=d["score"]))
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = dict(images=[{"id": i} for i in range(len(samples))],
                         categories=[{"id": k} for k in range(80)], annotations=gt_ann)
        g.createIndex()
        d = g.loadRes(dt) if dt else COCO()
        e = COCOeval(g, d, "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    return {"ap50_95": float(e.stats[0]), "ap50": float(e.stats[1])}


def metric(model, samples, preds):
    if task_of(model) == "classification":
        return {"top1": float(np.mean([p == y for (_, y), p in zip(samples, preds)]))}
    return coco_ap(samples, preds)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["quantize", "evaluate", "score"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp32", required=True, type=Path)
    ap.add_argument("--qdq", required=True, type=Path)
    ap.add_argument("--cls-root", type=Path)
    ap.add_argument("--det-root", type=Path)
    ap.add_argument("--det-gt", type=Path)
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--eval", type=int, default=500)
    ap.add_argument("--provider", choices=["cpu", "cpu-sim", "cuda", "trt"], default="cpu-sim")
    ap.add_argument("--reference-provider", choices=["cpu", "cpu-sim", "cuda", "trt"], default=None)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preds-only", action="store_true",
                    help="evaluate: store raw predictions only (e.g. on the Jetson without pycocotools); "
                         "score them later with the 'score' action")
    ap.add_argument("--preds", type=Path, help="score: predictions file written by evaluate --preds-only")
    a = ap.parse_args(argv)
    samples = (classification_samples(a.cls_root) if task_of(a.model) == "classification"
               else detection_samples(a.det_root, a.det_gt))
    import onnx
    input_name = onnx.load(str(a.fp32), load_external_data=False).graph.input[0].name
    calib, evals = split(samples, a.calib, a.eval)
    if a.action == "quantize":
        res = quantize(a.model, a.fp32, a.qdq, calib, input_name)
    elif a.action == "score":
        p = json.loads(a.preds.read_text())
        ref, cand = metric(a.model, evals, p["reference_preds"]), metric(a.model, evals, p["candidate_preds"])
        key = "top1" if "top1" in ref else "ap50_95"
        res = {"reference": ref, "candidate_int8": cand, "primary_metric": key,
               "relative_loss": (ref[key] - cand[key]) / ref[key] if ref[key] else None,
               "eval_images": len(evals), "reference_provider": p["reference_provider"],
               "candidate_provider": p["candidate_provider"], "seconds": p["seconds"], "preds": str(a.preds)}
    elif a.preds_only:
        h = harness(a.model)
        ref_p = a.reference_provider or {"trt": "cuda", "cpu-sim": "cpu"}.get(a.provider, a.provider)
        t0 = time.time()
        res = {"reference_preds": predict(a.model, session(a.fp32, ref_p), h, evals, input_name),
               "candidate_preds": predict(a.model, session(a.qdq, a.provider), h, evals, input_name),
               "reference_provider": ref_p, "candidate_provider": a.provider, "eval_images": len(evals),
               "seconds": time.time() - t0}
    else:
        h = harness(a.model)
        ref_p = a.reference_provider or {"trt": "cuda", "cpu-sim": "cpu"}.get(a.provider, a.provider)
        t0 = time.time()
        ref = metric(a.model, evals, predict(a.model, session(a.fp32, ref_p), h, evals, input_name))
        cand = metric(a.model, evals, predict(a.model, session(a.qdq, a.provider), h, evals, input_name))
        key = "top1" if "top1" in ref else "ap50_95"
        res = {"reference": ref, "candidate_int8": cand, "primary_metric": key,
               "relative_loss": (ref[key] - cand[key]) / ref[key] if ref[key] else None,
               "eval_images": len(evals), "reference_provider": ref_p, "candidate_provider": a.provider,
               "seconds": time.time() - t0}
    res.update({"model": a.model, "action": a.action, "fp32": str(a.fp32), "qdq": str(a.qdq)})
    if not a.preds_only:
        print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
