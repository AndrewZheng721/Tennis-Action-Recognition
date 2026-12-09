import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from action_models.common import LABELS
from action_models.data import Clips, load_clips
from action_models.models import build


def scores(pred, gold):
    rows = []
    f1s = []
    support = []
    for c, name in enumerate(LABELS):
        tp = int(((pred == c) & (gold == c)).sum())
        fp = int(((pred == c) & (gold != c)).sum())
        fn = int(((pred != c) & (gold == c)).sum())
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        rows.append((name, p, r, f1, tp + fn))
        f1s.append(f1)
        support.append(tp + fn)
    acc = float((pred == gold).mean()) if len(gold) else 0.0
    macro = float(np.mean(f1s)) if f1s else 0.0
    denom = sum(support) or 1
    weighted = float(sum(f * s for f, s in zip(f1s, support)) / denom)
    return acc, macro, weighted, rows


def confusion(pred, gold):
    k = len(LABELS)
    mat = np.zeros((k, k), np.int64)
    for g, p in zip(gold, pred):
        if 0 <= int(g) < k and 0 <= int(p) < k:
            mat[int(g), int(p)] += 1
    return mat


def evaluate(ckpt, joints, scores_np, lengths, labels, device, space):
    pack = torch.load(ckpt, map_location="cpu")
    name = pack.get("model")
    if name is None:
        raise SystemExit(f"权重里没有模型名: {ckpt}")
    model = build(name).to(device)
    model.load_state_dict(pack["state"])
    model.eval()
    loader = DataLoader(Clips(joints, scores_np, lengths, labels, False, space), batch_size=8, shuffle=False)
    pred = []
    elapsed = 0.0
    n = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            pred.append(out.argmax(dim=1).cpu())
            n += int(x.shape[0])
    pred = torch.cat(pred).numpy() if pred else np.zeros(0, np.int64)
    gold = np.asarray(labels)
    acc, macro, weighted, rows = scores(pred, gold)
    return {
        "name": name,
        "acc": acc,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "ms": 1000.0 * elapsed / max(n, 1),
        "rows": rows,
        "cm": confusion(pred, gold),
        "n": n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="action_label/data/test.npz")
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--out", default="action_models/runs/test.csv")
    p.add_argument("--space", default="auto", choices=["auto", "2d", "3d"])
    args = p.parse_args()
    joints, sc, lengths, labels, _ = load_clips(args.data)
    if args.space == "auto":
        step = max(1, len(lengths) // 20)
        zs = [float(np.abs(joints[i, : max(1, int(lengths[i])), :, 2]).mean()) for i in range(0, len(lengths), step)]
        args.space = "3d" if zs and float(np.mean(zs)) > 1e-3 else "2d"
    print("space", args.space)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("test", len(labels))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "n", "accuracy", "macro_f1", "weighted_f1", "ms", "class", "precision", "recall", "f1", "support"])
        for ckpt in args.ckpt:
            result = evaluate(ckpt, joints, sc, lengths, labels, device, args.space)
            print(
                result["name"],
                f"acc {result['acc']:.4f}",
                f"macro_f1 {result['macro_f1']:.4f}",
                f"weighted_f1 {result['weighted_f1']:.4f}",
                f"{result['ms']:.2f} ms",
            )
            print("confusion gold\\pred", list(LABELS))
            print(result["cm"])
            for name, prec, rec, f1, support in result["rows"]:
                print(f"  {name} P {prec:.4f} R {rec:.4f} F1 {f1:.4f} n {support}")
                w.writerow([result["name"], result["n"], f"{result['acc']:.4f}", f"{result['macro_f1']:.4f}", f"{result['weighted_f1']:.4f}", f"{result['ms']:.2f}", name, f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}", support])
    print(out)


if __name__ == "__main__":
    main()
