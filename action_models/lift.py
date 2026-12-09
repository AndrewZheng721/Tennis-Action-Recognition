import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from action_models.models.motionbert import DSTformer

_PAIRS = ((1, 4), (2, 5), (3, 6), (11, 14), (12, 15), (13, 16))
_PERM = list(range(17))
for _a, _b in _PAIRS:
    _PERM[_a], _PERM[_b] = _PERM[_b], _PERM[_a]
_H2C = (10, 10, 10, 10, 10, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3)


def coco_h36m(xy, conf):
    out = np.zeros((len(xy), 17, 3), np.float32)
    out[:, 0, :2] = (xy[:, 11] + xy[:, 12]) * 0.5
    out[:, 0, 2] = np.minimum(conf[:, 11], conf[:, 12])
    for dst, src in ((1, 12), (2, 14), (3, 16), (4, 11), (5, 13), (6, 15), (11, 5), (12, 7), (13, 9), (14, 6), (15, 8), (16, 10)):
        out[:, dst, :2] = xy[:, src]
        out[:, dst, 2] = conf[:, src]
    out[:, 8, :2] = (xy[:, 5] + xy[:, 6]) * 0.5
    out[:, 8, 2] = np.minimum(conf[:, 5], conf[:, 6])
    out[:, 7, :2] = (out[:, 0, :2] + out[:, 8, :2]) * 0.5
    out[:, 7, 2] = np.minimum(out[:, 0, 2], out[:, 8, 2])
    out[:, 9, :2] = (out[:, 8, :2] + xy[:, 0]) * 0.5
    out[:, 9, 2] = np.minimum(out[:, 8, 2], conf[:, 0])
    out[:, 10, :2] = xy[:, 0]
    out[:, 10, 2] = conf[:, 0]
    return out


def crop_scale(motion):
    result = motion.copy()
    valid = motion[motion[..., 2] > 0][:, :2]
    if len(valid) < 4:
        result[..., :2] = 0
        return result
    xmin, ymin = valid.min(axis=0)
    xmax, ymax = valid.max(axis=0)
    scale = max(float(xmax - xmin), float(ymax - ymin))
    if scale < 1e-6:
        result[..., :2] = 0
        return result
    xs = (xmin + xmax - scale) / 2
    ys = (ymin + ymax - scale) / 2
    result[..., 0] = (motion[..., 0] - xs) / scale
    result[..., 1] = (motion[..., 1] - ys) / scale
    result[..., :2] = np.clip((result[..., :2] - 0.5) * 2, -1, 1)
    result[motion[..., 2] <= 0, :2] = 0
    return result


def flip_pose(x):
    y = x[:, :, _PERM, :].clone()
    y[..., 0] *= -1
    return y


def load_lifter(path):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt
    if isinstance(state, dict):
        for key in ("model_pos", "model", "state_dict", "module"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    clean = {}
    for k, v in state.items():
        if not torch.is_tensor(v):
            continue
        k = k.replace("module.", "")
        if k.startswith("backbone."):
            k = k[len("backbone.") :]
        clean[k] = v
    dim_feat, dim_rep, depth = 256, 512, 5
    for k, v in clean.items():
        if k.endswith("pre_logits.fc.weight"):
            dim_rep, dim_feat = int(v.shape[0]), int(v.shape[1])
        if k.startswith("blocks_st.") and k.endswith("norm1_s.weight"):
            depth = max(depth, int(k.split(".")[1]) + 1)
    model = DSTformer(dim_feat=dim_feat, dim_rep=dim_rep, depth=depth, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0)
    own = model.state_dict()
    filt = {k: v for k, v in clean.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
    model.load_state_dict(filt, strict=False)
    if len(filt) < len(own) * 0.5:
        raise SystemExit(f"预训练对上 {len(filt)}/{len(own)}，不能用来做 2D 转 3D")
    print("lifter", len(filt), "/", len(own), "dim", dim_feat)
    model.eval()
    return model


def lift_batch(model, batch, device):
    x = torch.from_numpy(np.stack(batch)).to(device)
    with torch.no_grad():
        a = model.lift(x)
        b = flip_pose(model.lift(flip_pose(x)))
    return ((a + b) * 0.5).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--pretrain", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    src = np.load(args.data, allow_pickle=True)
    joints = src["joints"]
    scores = src["scores"]
    lengths = src["lengths"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_lifter(args.pretrain).to(device)
    out = np.zeros_like(joints)
    groups = defaultdict(list)
    for i, n in enumerate(lengths):
        groups[int(n)].append(i)
    done = 0
    for n, ids in groups.items():
        if n < 1:
            continue
        for s in range(0, len(ids), args.batch):
            chunk = ids[s : s + args.batch]
            batch = []
            for i in chunk:
                xy = joints[i, :n, :, :2]
                conf = scores[i, :n]
                conf = np.where(conf >= 0.3, conf, 0).astype(np.float32)
                batch.append(crop_scale(coco_h36m(xy, conf)))
            pred = lift_batch(model, batch, device)
            for i, xyz in zip(chunk, pred):
                out[i, :n] = xyz[:, _H2C, :]
            done += len(chunk)
            print("lift", done, "/", len(lengths))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(joints=out, scores=scores, lengths=lengths, labels=src["labels"], subjects=src["subjects"])
    if "keys" in src.files:
        payload["keys"] = src["keys"]
    np.savez_compressed(path, **payload)
    print(path, "mean_z", float(np.abs(out[..., 2]).mean()))


if __name__ == "__main__":
    main()
