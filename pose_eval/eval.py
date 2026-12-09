import argparse
import csv
import json
from pathlib import Path

import numpy as np

SIGMAS = np.array(
    [.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89],
    dtype=np.float64,
) / 10.0
OKS_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)
_RTMPOSE = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip"
)


def load_gt(root):
    root = Path(root)
    ann_dir = root / "annotations"
    gts = {}
    for path in sorted(ann_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        images = {int(im["id"]): im for im in data["images"]}
        for ann in data["annotations"]:
            if ann.get("iscrowd"):
                continue
            kpt = np.asarray(ann["keypoints"], dtype=np.float32).reshape(-1, 3)[:17]
            image = images[int(ann["image_id"])]
            file_path = (ann_dir / image["path"]).resolve()
            box = [float(v) for v in ann["bbox"]]
            area = float(ann.get("area") or box[2] * box[3])
            gts.setdefault(int(ann["image_id"]), []).append(
                {"kpts": kpt, "bbox": box, "area": area, "path": file_path}
            )
    return gts


def coco_scores(gts, dts, max_det=20):
    n_gt = sum(len(v) for v in gts.values())
    tps = [[] for _ in OKS_THRS]
    scores = [[] for _ in OKS_THRS]
    vars_ = (SIGMAS * 2) ** 2
    for image_id, gt_list in gts.items():
        dt_list = sorted(dts.get(image_id, []), key=lambda d: -d["score"])[:max_det]
        if not dt_list:
            continue
        ious = np.zeros((len(dt_list), len(gt_list)), dtype=np.float64)
        for j, gt in enumerate(gt_list):
            g = gt["kpts"]
            vis = g[:, 2] > 0
            for i, dt in enumerate(dt_list):
                if vis.any():
                    d = dt["kpts"][:, :2] - g[:, :2]
                    e = (d[:, 0] ** 2 + d[:, 1] ** 2) / vars_ / (gt["area"] + np.spacing(1)) / 2
                    e = e[vis]
                    ious[i, j] = np.exp(-e).sum() / e.shape[0]
                else:
                    bb = gt["bbox"]
                    x0, y0 = bb[0] - bb[2], bb[1] - bb[3]
                    x1, y1 = bb[0] + bb[2] * 2, bb[1] + bb[3] * 2
                    xy = dt["kpts"][:, :2]
                    inside = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
                    ious[i, j] = inside.mean()
        for t, thr in enumerate(OKS_THRS):
            taken = np.zeros(len(gt_list), dtype=bool)
            for i, dt in enumerate(dt_list):
                scores[t].append(dt["score"])
                hit = 0
                if len(gt_list):
                    for j in np.argsort(-ious[i]):
                        if taken[j] or ious[i, j] < thr:
                            continue
                        taken[j] = True
                        hit = 1
                        break
                tps[t].append(hit)
    prec = np.zeros((len(OKS_THRS), len(REC_THRS)))
    rec = np.zeros(len(OKS_THRS))
    if n_gt == 0:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR": 0.0, "n": 0}
    for t in range(len(OKS_THRS)):
        if not scores[t]:
            continue
        order = np.argsort(-np.asarray(scores[t], dtype=np.float64))
        tp = np.cumsum(np.asarray(tps[t], dtype=np.float64)[order])
        fp = np.cumsum(1.0 - np.asarray(tps[t], dtype=np.float64)[order])
        rc = tp / n_gt
        pr = tp / np.maximum(tp + fp, 1e-9)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        rec[t] = rc[-1]
        for i, rthr in enumerate(REC_THRS):
            inds = np.where(rc >= rthr)[0]
            prec[t, i] = pr[inds[0]] if len(inds) else 0.0
    return {
        "AP": float(prec.mean()),
        "AP50": float(prec[0].mean()),
        "AP75": float(prec[5].mean()),
        "AR": float(rec.mean()),
        "n": n_gt,
    }


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_rtmpose():
    from action_models.pose import _preload_cudnn

    _preload_cudnn()
    from rtmlib import RTMPose

    kw = dict(onnx_model=_RTMPOSE, model_input_size=(192, 256), to_openpose=False, backend="onnxruntime")
    device = _device()
    try:
        return RTMPose(device=device, **kw)
    except Exception:
        if device == "cpu":
            raise
        return RTMPose(device="cpu", **kw)


def load_detector(path):
    from ultralytics import YOLO

    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return YOLO(path)


def people(det, frame, conf):
    pred = det.predict(frame, classes=[0], verbose=False, conf=conf)[0]
    if pred.boxes is None or len(pred.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    xyxy = pred.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    score = pred.boxes.conf.detach().cpu().numpy().astype(np.float32)
    order = np.argsort(-score)[:20]
    return xyxy[order], score[order]


def topdown(model, frame, boxes):
    if len(boxes) == 0:
        return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
    out = model(frame, np.asarray(boxes, dtype=np.float32))
    kpts = np.asarray(out[0], dtype=np.float32)
    scores = np.asarray(out[1], dtype=np.float32)
    if kpts.ndim == 2:
        kpts = kpts[None]
        scores = scores[None]
    if kpts.shape[-2] < 17:
        raise RuntimeError(f"关键点数 {kpts.shape[-2]}，需要 COCO 17")
    return kpts[:, :17, :2], scores[:, :17]


def yolo_pose(model, frame, conf):
    result = model.predict(frame, verbose=False, conf=conf, imgsz=1280)[0]
    if result.keypoints is None or result.keypoints.xy is None or result.boxes is None:
        return []
    xy = result.keypoints.xy.detach().cpu().numpy()
    box_score = result.boxes.conf.detach().cpu().numpy()
    out = []
    for i in range(min(len(xy), len(box_score), 20)):
        out.append({"kpts": xy[i, :17], "score": float(box_score[i])})
    return out


def run_model(name, gts, args):
    import cv2
    from tqdm import tqdm

    dts = {image_id: [] for image_id in gts}
    items = []
    for image_id, gt_list in gts.items():
        items.append((image_id, gt_list[0]["path"]))
    if args.limit:
        items = items[: args.limit]
    if name == "yolo26":
        model = load_detector(args.yolo_pose)
        for image_id, path in tqdm(items, desc=name):
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            dts[image_id] = yolo_pose(model, frame, args.conf)
        return dts
    det = load_detector(args.det)
    pose = load_rtmpose() if name == "rtmpose" else None
    if name == "vitpose":
        from action_models.pose import load_vitpose

        pose = load_vitpose()
    for image_id, path in tqdm(items, desc=name):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        boxes, scores = people(det, frame, args.conf)
        kpts, _ = topdown(pose, frame, boxes)
        n = min(len(kpts), len(scores))
        dts[image_id] = [{"kpts": kpts[i], "score": float(scores[i])} for i in range(n)]
    return dts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="Tennis_Mendeley_Dataset")
    p.add_argument("--models", nargs="+", default=["rtmpose", "yolo26", "vitpose"])
    p.add_argument("--det", default="weights/yolo26m.pt")
    p.add_argument("--yolo-pose", default="weights/yolo26m-pose.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="pose_eval/results.csv")
    args = p.parse_args()
    gts = load_gt(args.root)
    if args.limit:
        keep = set(list(gts)[: args.limit])
        gts = {k: v for k, v in gts.items() if k in keep}
    rows = []
    for name in args.models:
        dts = run_model(name, gts, args)
        stat = coco_scores(gts, dts)
        stat["model"] = name
        rows.append(stat)
        print(
            f"{name}  n={stat['n']}  AP={stat['AP']:.4f}  AP50={stat['AP50']:.4f}  "
            f"AP75={stat['AP75']:.4f}  AR={stat['AR']:.4f}"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "n", "AP", "AP50", "AP75", "AR"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})
    print(out)


if __name__ == "__main__":
    main()
