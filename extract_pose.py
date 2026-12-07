#!/usr/bin/env python3
"""
第一步: 3D 骨架提取

默认链 (--chain rtm, 论文最优链, Elev-12 macro 86.0~87.9%):
  A. RF-DETR 逐帧行人检测 (GPU; person 类, conf>=0.3)
  B. RTMPose-x 2D 姿态 (onnxruntime CPU; 每帧取最大面积行人框, crop 外扩 20%,
     288x384 输入; 后处理: conf<0.3 置缺 -> 逐关节线性插值 -> 中值滤波 5)
  C. VP3D-TCN 3D 提升 (weights/vp3d_tcn_lifter.pt; 5 层膨胀因果 TCN, 窗 81  stride 40;
     joints3d = [x-髋, -(y-髋), z_tcn*肩宽像素], x/y 取 2D 像素, z 为米制)

legacy 链 (--chain mediapipe, 旧版 MediaPipe BlazePose, 纯 CPU):
  保留 full / crop / tiles 三种机位模式, 供无法安装 RF-DETR 环境时使用;
  精度明显低于 RTM 链 (高视角漏检率高), 仅作备用。

输出统一 JSON schema:
  {"fps", "width", "height", "pose_estimator", "keypoints_format",
   "person_0": [{"frame_id", "joints2d" [17,2] 像素, "joints3d" [17,3],
                 "bbox" [x0,y0,x1,y1], "confidence" [17]}, ...]}

用法:
  # RTM 链 (默认, 一条命令跑完 A->B->C)
  python extract_pose.py --video in.mp4 --out in_pose.json

  # 已有检测缓存时跳过 A 阶段 (例如在多机/多环境分工时)
  python extract_pose.py --video in.mp4 --out in_pose.json --det-cache det.npz

  # legacy MediaPipe 链
  python extract_pose.py --video in.mp4 --out in_pose.json --chain mediapipe --mode full
"""
import os
import json
import time
import argparse
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CONF_TH = 0.3          # 2D 关键点置信度阈值 (低于则置缺, 后续插值)
DET_THRESH = 0.3       # RF-DETR 检测置信度阈值
MARGIN = 0.2           # RTMPose crop 外扩比例
LIFT_WINDOW = 81       # TCN 提升滑窗


# ======================================================================
# RTM 链 · 阶段 A: RF-DETR 行人检测
# ======================================================================

def rfdetr_detect(video, det_thresh, device, weights=None):
    """逐帧 RF-DETR 检测 -> boxes [n] object array (每帧 (K,4) xyxy), confs [n] (K,)"""
    try:
        from rfdetr import RFDETRBase
    except ImportError:
        raise SystemExit(
            "未安装 rfdetr。pip install rfdetr (首次运行会自动下载 rf-detr-base.pth "
            "约 370MB); 或用 --det-cache 复用已有检测 npz 跳过本阶段。")
    kw = {}
    if weights:
        kw["pretrain_weights"] = weights
    det = RFDETRBase(device=device, **kw)
    cap = cv2.VideoCapture(video)
    boxes_all, confs_all = [], []
    t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        d = det.predict(fr, threshold=det_thresh)
        sel = [(b, float(c)) for b, c, l in zip(d.xyxy, d.confidence, d.class_id) if l == 1]
        if sel:
            boxes_all.append(np.array([s[0] for s in sel], np.float32))
            confs_all.append(np.array([s[1] for s in sel], np.float32))
        else:
            boxes_all.append(np.zeros((0, 4), np.float32))
            confs_all.append(np.zeros((0,), np.float32))
        if len(boxes_all) % 200 == 0:
            el = time.time() - t0
            print(f"  [DET] {len(boxes_all)} 帧 {el:.0f}s", flush=True)
    cap.release()
    print(f"[DET] 完成 {len(boxes_all)} 帧 ({time.time()-t0:.0f}s)", flush=True)
    return boxes_all, confs_all


# ======================================================================
# RTM 链 · 阶段 B: RTMPose-x 2D 姿态 (onnxruntime, 多进程 CPU)
# ======================================================================

_G = {}


def _init_pose_worker(onnx_path):
    os.environ["OMP_NUM_THREADS"] = "2"
    from rtmlib import RTMPose
    _G["pose"] = RTMPose(onnx_model=onnx_path, model_input_size=(288, 384),
                         backend="onnxruntime", device="cpu")


def _pose_frame(task):
    """(frame_idx, img, bbox) -> (frame_idx, kps17x2 全帧坐标, scores17)"""
    fi, img, b = task
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in b]
    mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    cx2, cy2 = min(W, int(x2 + mx)), min(H, int(y2 + my))
    if cx2 - cx1 < 20 or cy2 - cy1 < 20:
        return fi, None, None
    crop = img[cy1:cy2, cx1:cx2]
    kps, scores = _G["pose"](crop)
    k = kps[0] + np.array([cx1, cy1], np.float32)
    return fi, k.astype(np.float32), scores[0].astype(np.float32)


def _interp_nan(arr):
    """[T,J,C] 含 nan -> 逐关节线性插值 (首尾常数外推); 全缺关节置 0"""
    T = arr.shape[0]
    tt = np.arange(T)
    out = arr.copy()
    for j in range(arr.shape[1]):
        for c in range(arr.shape[2]):
            v = arr[:, j, c]
            m = np.isnan(v)
            if m.all():
                out[:, j, c] = 0.0
            elif m.any():
                out[:, j, c] = np.interp(tt, tt[~m], v[~m])
    return out


def rtmpose_2d(video, boxes_all, onnx_path, workers):
    """返回 k2d [n,17,2] (已插值+中值滤波), sc [n,17], bbox [n,4]"""
    from multiprocessing import Pool
    from scipy.ndimage import median_filter
    n = len(boxes_all)
    bbox = np.zeros((n, 4), np.float32)

    def gen():  # 流式产帧, 避免高分辨率全帧驻留内存
        cap = cv2.VideoCapture(video)
        fi = 0
        while fi < n:
            ok, fr = cap.read()
            if not ok:
                break
            if len(boxes_all[fi]):
                areas = (boxes_all[fi][:, 2] - boxes_all[fi][:, 0]) * \
                        (boxes_all[fi][:, 3] - boxes_all[fi][:, 1])
                b = boxes_all[fi][areas.argmax()]       # 主球员 = 最大面积框
                bbox[fi] = b
                yield (fi, fr, b)
            fi += 1
        cap.release()

    results = {}
    t0 = time.time()
    with Pool(workers, initializer=_init_pose_worker, initargs=(onnx_path,)) as pool:
        for cnt, (fi, k, s) in enumerate(
                pool.imap_unordered(_pose_frame, gen(), chunksize=16)):
            if k is not None:
                results[fi] = (k, s)
            if (cnt + 1) % 1000 == 0:
                print(f"  [POSE] {cnt+1} 帧 {time.time()-t0:.0f}s", flush=True)

    k2d = np.full((n, 17, 2), np.nan, np.float32)
    sc = np.zeros((n, 17), np.float32)
    for f_, (k, s) in results.items():
        k2d[f_] = k
        sc[f_] = s
    k2d[sc < CONF_TH] = np.nan
    det_ratio = float((~np.isnan(k2d[:, 0, 0])).mean())
    k2d = _interp_nan(k2d)
    k2d = median_filter(k2d, size=(5, 1, 1), mode="nearest")
    print(f"[POSE] 完成 {len(results)}/{n} 帧 det_ratio={det_ratio:.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return k2d, sc, bbox


# ======================================================================
# RTM 链 · 阶段 C: VP3D-TCN 3D 提升
# ======================================================================

def _build_tcn():
    import torch
    import torch.nn as nn

    class VideoPose3DTCN(nn.Module):
        """5 层 dilated 因果卷积, 感受野约 125 帧"""

        def __init__(self, num_joints=17, filter_widths=(3, 3, 3, 3, 3),
                     channels=512, dropout=0.2):
            super().__init__()
            self.num_joints = num_joints
            self.expand = nn.Sequential(
                nn.ConstantPad1d((filter_widths[0] - 1, 0), 0),
                nn.Conv1d(num_joints * 2, channels, filter_widths[0], bias=False),
                nn.BatchNorm1d(channels), nn.ReLU(inplace=True), nn.Dropout(dropout))
            self.layers = nn.ModuleList()
            for i, fw in enumerate(filter_widths[1:]):
                dilation = 2 ** i
                self.layers.append(nn.ModuleDict({
                    "pad": nn.ConstantPad1d(((fw - 1) * dilation, 0), 0),
                    "conv": nn.Conv1d(channels, channels, fw, dilation=dilation,
                                      bias=False),
                    "bn": nn.BatchNorm1d(channels),
                    "relu": nn.ReLU(inplace=True),
                    "drop": nn.Dropout(dropout)}))
            self.shrink = nn.Conv1d(channels, num_joints * 3, 1)

        def forward(self, x):                    # [B,T,34] -> [B,T,17,3]
            x = x.permute(0, 2, 1)
            x = self.expand(x)
            for layer in self.layers:
                res = x
                x = layer["drop"](layer["relu"](layer["bn"](
                    layer["conv"](layer["pad"](x))))) + res
            x = self.shrink(x).permute(0, 2, 1)
            return x.view(x.size(0), x.size(1), self.num_joints, 3)

    return VideoPose3DTCN


def _shoulder_px(k2d):
    s = np.linalg.norm(k2d[:, 5] - k2d[:, 6], axis=1)
    s = s[~np.isnan(s)]
    s = s[s > 1]
    return float(np.median(s)) if len(s) else 100.0


def lift_3d(k2d, ckpt_path, device, window=LIFT_WINDOW):
    """k2d [N,17,2] 像素 -> joints3d [N,17,3] (x/y=2D 髋相对像素(y 取负), z=米)"""
    import torch
    model = _build_tcn()().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[LIFT] ckpt epoch={ckpt.get('epoch')} val_mse={ckpt.get('val_mse')}",
          flush=True)

    T0 = len(k2d)
    scale = _shoulder_px(k2d)
    hip = (k2d[:, 11] + k2d[:, 12]) / 2
    kn = (k2d - hip[:, None]) / scale
    T = T0
    if T < window:
        kn = np.pad(kn, ((0, window - T), (0, 0)), mode="edge")
        T = window
    stride = window // 2
    pred = np.zeros((T, 17, 3), np.float32)
    cnt = np.zeros(T, np.float32)
    with torch.no_grad():
        for s0 in range(0, T - window + 1, stride):
            x = torch.from_numpy(kn[s0:s0 + window].reshape(1, window, -1))
            p = model(x.float().to(device))[0].cpu().numpy()
            pred[s0:s0 + window] += p
            cnt[s0:s0 + window] += 1
    pred /= np.maximum(cnt[:, None, None], 1e-8)
    pred = pred[:T0]
    j3 = np.zeros((T0, 17, 3), np.float32)
    j3[:, :, 0] = k2d[:, :, 0] - hip[:, 0, None]
    j3[:, :, 1] = -(k2d[:, :, 1] - hip[:, 1, None])
    j3[:, :, 2] = pred[:, :, 2] * scale
    return j3


def run_rtm_chain(args):
    # A. 检测
    if args.det_cache and os.path.exists(args.det_cache):
        print(f"[DET] 复用缓存 {args.det_cache}")
        det = np.load(args.det_cache, allow_pickle=True)
        boxes_all, confs_all = list(det["boxes"]), list(det["confs"])
    else:
        boxes_all, confs_all = rfdetr_detect(args.video, args.det_thresh,
                                             args.device, args.rfdetr_weights)
        if args.save_det:
            np.savez(args.save_det, boxes=np.array(boxes_all, dtype=object),
                     confs=np.array(confs_all, dtype=object), n_frames=len(boxes_all))
            print(f"[DET] 缓存 -> {args.save_det}")
    n = len(boxes_all)

    # B. 2D 姿态
    if not os.path.exists(args.rtmpose_onnx):
        raise SystemExit(
            f"RTMPose-x onnx 不存在: {args.rtmpose_onnx}\n"
            "下载 (约 200MB):\n  https://download.openmmlab.com/mmpose/v1/projects/"
            "rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9"
            "_20230629.zip\n解压后将 end2end.onnx 放到 weights/ 或用 --rtmpose-onnx 指定。")
    k2d, sc, bbox = rtmpose_2d(args.video, boxes_all, args.rtmpose_onnx, args.workers)

    # C. 3D 提升 (只对检测到的帧, 与训练/评估口径一致: person_0 只含有框帧)
    det_frames = [f for f in range(n) if len(boxes_all[f])]
    j3 = lift_3d(k2d[det_frames], args.lifter_ckpt, args.device)

    frs = []
    for i, f_ in enumerate(det_frames):
        frs.append({"frame_id": int(f_),
                    "joints2d": np.round(k2d[f_], 1).tolist(),
                    "joints3d": np.round(j3[i], 4).tolist(),
                    "bbox": np.round(bbox[f_], 1).tolist(),
                    "confidence": np.round(sc[f_], 3).tolist()})
    cap = cv2.VideoCapture(args.video)
    meta = {"fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    out = {**meta, "pose_estimator": "rfdetr-base + rtmpose-x(onnx) + vp3d-tcn",
           "keypoints_format": "coco17_3d", "person_0": frs}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"[SAVE] {args.out}  frames={len(frs)}/{n}", flush=True)


# ======================================================================
# legacy: MediaPipe BlazePose 链 (纯 CPU) —— 与旧版 extract_pose.py 逐字一致
# ======================================================================

MP33_TO_COCO17 = {
    0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14,
    9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,
}
VIS_THRESHOLD = 0.3


def parse_tiles(s):
    """'x0 x1 y0 y1,x0 x1 y0 y1' -> [(x0,x1,y0,y1), ...]"""
    tiles = []
    for part in s.split(","):
        v = [float(x) for x in part.split()]
        assert len(v) == 4, f"--tiles 格式错误: {s}"
        tiles.append(tuple(v))
    return tiles


def lm_to_coco17(lm, W, H, x_off=0.0, y_off=0.0):
    """BlazePose 33 点 -> COCO17; 像素坐标 (x_off/y_off 为 tile 在原图中的偏移)"""
    j2 = np.zeros((17, 2), np.float32)
    j3 = np.zeros((17, 3), np.float32)
    for coco, mpi in MP33_TO_COCO17.items():
        p = lm[mpi]
        if p.visibility < VIS_THRESHOLD:
            continue
        j2[coco] = (x_off + p.x * W, y_off + p.y * H)
        j3[coco] = (x_off + p.x * W, -(y_off + p.y * H), p.z)
    return j2, j3


def bbox_of(j2):
    vis = j2[:, 0] > 0
    if not vis.any():
        return None
    return (float(j2[vis, 0].min()), float(j2[vis, 1].min()),
            float(j2[vis, 0].max()), float(j2[vis, 1].max()))


def run_mediapipe_chain(args):
    import mediapipe as mp
    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"打不开视频: {args.video}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if args.mode == "crop":
        assert args.crop is not None, "crop 模式需要 --crop X0 X1 Y0 Y1"
        regions = [tuple(args.crop)]
    elif args.mode == "tiles":
        assert args.tiles, "tiles 模式需要 --tiles 'x0 x1 y0 y1,x0 x1 y0 y1'"
        regions = parse_tiles(args.tiles)
    else:
        regions = [(0.0, float(W), 0.0, float(H))]

    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                  min_detection_confidence=0.3)
    frames_out = []
    fid = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        best = None  # tiles 模式: (bbox_h, j2, j3)
        for (x0, x1, y0, y1) in regions:
            crop = img[int(y0):int(y1), int(x0):int(x1)]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2)) \
                if args.mode in ("crop", "tiles") else crop
            r = pose.process(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks is None:
                continue
            rw = (x1 - x0) if args.mode in ("crop", "tiles") else W
            rh = (y1 - y0) if args.mode in ("crop", "tiles") else H
            j2, j3 = lm_to_coco17(r.pose_landmarks.landmark, rw, rh, x0, y0)
            if np.abs(j3).sum() == 0:
                continue
            if args.mode == "tiles":
                bb = bbox_of(j2)
                if bb is None or bb[3] < args.feet_y_min:
                    continue
                hbox = bb[3] - bb[1]
                if best is None or hbox > best[0]:
                    best = (hbox, j2, j3)
            elif args.mode == "full":
                bb = bbox_of(j2)
                if bb is None:
                    continue
                if bb[3] <= H + 20 and (bb[3] - bb[1]) >= args.min_h \
                        and bb[0] >= -20 and bb[2] <= W + 20:
                    best = (0, j2, j3)
            else:  # crop
                best = (0, j2, j3)
                break  # 单个裁剪框, 取首个检出即可
        if best is not None:
            j2, j3 = best[1], best[2]
            frames_out.append({"frame_id": fid,
                               "joints2d": np.round(j2, 2).tolist(),
                               "joints3d": np.round(j3, 4).tolist(),
                               "bbox": bbox_of(j2) or [0, 0, 0, 0]})
        fid += 1
        if fid % 1000 == 0:
            print(f"[POSE] {fid} 帧, 检出 {len(frames_out)}", flush=True)
    cap.release()
    pose.close()

    data = {"fps": fps, "width": W, "height": H, "ground_y": 0,
            "source": f"mediapipe_blazepose_static_{args.mode}",
            "person_0": frames_out}
    with open(args.out, "w") as f:
        json.dump(data, f)
    print(f"[OK] {len(frames_out)}/{fid} 帧有检出 -> {args.out}")


# ======================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chain", default="rtm", choices=["rtm", "mediapipe"],
                    help="rtm=论文最优链 (默认); mediapipe=legacy 备用")
    # RTM 链参数
    ap.add_argument("--det-cache", default="", help="复用 RF-DETR 检测 npz, 跳过阶段 A")
    ap.add_argument("--save-det", default="", help="保存 RF-DETR 检测 npz 到该路径")
    ap.add_argument("--rfdetr-weights", default="",
                    help="rf-detr-base.pth 路径 (默认由 rfdetr 包自动下载)")
    ap.add_argument("--rtmpose-onnx",
                    default=os.path.join(HERE, "weights", "rtmpose-x_end2end.onnx"),
                    help="RTMPose-x onnx 路径")
    ap.add_argument("--lifter-ckpt",
                    default=os.path.join(HERE, "weights", "vp3d_tcn_lifter.pt"),
                    help="VP3D-TCN 提升权重")
    ap.add_argument("--det-thresh", type=float, default=DET_THRESH)
    ap.add_argument("--workers", type=int, default=6, help="RTMPose CPU 进程数")
    ap.add_argument("--device", default="cuda:0")
    # legacy MediaPipe 参数
    ap.add_argument("--mode", default="full", choices=["full", "crop", "tiles"])
    ap.add_argument("--crop", nargs=4, type=float, default=[400, 1500, 520, 1080],
                    metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--tiles", type=str, default="250 1000 520 1080,950 1750 520 1080")
    ap.add_argument("--feet-y-min", type=float, default=580)
    ap.add_argument("--min-h", type=float, default=200)
    args = ap.parse_args()

    if args.chain == "rtm":
        run_rtm_chain(args)
    else:
        run_mediapipe_chain(args)


if __name__ == "__main__":
    main()
