import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from action_models.common import LABELS
from action_models.data import Clips, load_clips, split_subjects
from action_models.models import MODELS, build

_CFG = {
    "skateformer": dict(epochs=80, batch=8, lr=1e-3, wd=0.05, warmup=5, opt="adamw"),
    "skelformer": dict(epochs=60, batch=8, lr=1e-2, wd=5e-4, warmup=5, opt="sgd"),
    "motionbert": dict(epochs=60, batch=8, lr=1e-4, wd=0.01, warmup=5, opt="adamw"),
    "skeleton_prompt": dict(epochs=60, batch=8, lr=1e-3, wd=0.01, warmup=5, opt="adamw"),
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(epoch, epochs, warmup, base):
    if epoch < warmup:
        return base * float(epoch + 1) / float(warmup)
    t = (epoch - warmup) / max(1, epochs - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))


def class_weight(labels, device):
    count = np.bincount(labels, minlength=len(LABELS)).astype(np.float32)
    if (count == 0).any():
        missing = [LABELS[i] for i, c in enumerate(count) if c == 0]
        raise SystemExit("训练集缺类: " + ",".join(missing))
    w = count.sum() / count
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def macro_f1(pred, gold):
    scores = []
    for c in range(len(LABELS)):
        tp = int(((pred == c) & (gold == c)).sum())
        fp = int(((pred == c) & (gold != c)).sum())
        fn = int(((pred != c) & (gold == c)).sum())
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        scores.append(2 * p * r / (p + r + 1e-8))
    return float(np.mean(scores))


def load_pretrain(model, path, name):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_pos", "module"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    state = {k.replace("module.", ""): v for k, v in state.items() if torch.is_tensor(v)}
    own = model.state_dict()
    stripped = {}
    for k, v in state.items():
        for prefix in ("backbone.", "module.backbone.", "model."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
                break
        if name == "motionbert" and not k.startswith("backbone.") and ("blocks_" in k or k.startswith("joints_embed") or "embed" in k or k.startswith("head") or k.startswith("pre_logits") or k.startswith("ts_attn") or k.startswith("norm")):
            k = "backbone." + k
        if k in own and own[k].shape == v.shape:
            stripped[k] = v
    missing, _ = model.load_state_dict(stripped, strict=False)
    print(f"pretrain {len(stripped)} tensors, missing {len(missing)}, skipped {len(state) - len(stripped)}")
    return len(stripped)


def run_epoch(model, loader, opt, loss_fn, device, train):
    model.train(train)
    total, correct, n = 0.0, 0, 0
    preds, golds = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if train:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        total += float(loss.item()) * y.numel()
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum())
        n += int(y.numel())
        preds.append(pred.detach().cpu())
        golds.append(y.detach().cpu())
    pred = torch.cat(preds).numpy()
    gold = torch.cat(golds).numpy()
    return total / max(n, 1), correct / max(n, 1), macro_f1(pred, gold)


def fit(name, args, joints, scores, lengths, labels, subjects, device):
    cfg = dict(_CFG[name])
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch:
        cfg["batch"] = args.batch
    if args.lr:
        cfg["lr"] = args.lr
    train_i, val_i = split_subjects(subjects)
    train_set = Clips(joints[train_i], scores[train_i], lengths[train_i], labels[train_i], True, args.space)
    val_set = Clips(joints[val_i], scores[val_i], lengths[val_i], labels[val_i], False, args.space)
    train_loader = DataLoader(train_set, batch_size=cfg["batch"], shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=cfg["batch"], shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    if len(train_i) == 0 or len(val_i) == 0:
        raise SystemExit("按演员划分后训练或验证为空")
    model = build(name).to(device)
    loaded = load_pretrain(model, args.pretrain, name) if args.pretrain else 0
    if name == "skeleton_prompt" and loaded:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("prompt") or n.startswith("cls")
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg["opt"] == "sgd":
        opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"])
    else:
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight(labels[train_i], device), label_smoothing=0.1)
    out = Path(args.save) / name
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    print(name, "params", sum(p.numel() for p in params), "train", len(train_set), "val", len(val_set))
    for epoch in range(cfg["epochs"]):
        lr = lr_at(epoch, cfg["epochs"], cfg["warmup"], cfg["lr"])
        for group in opt.param_groups:
            group["lr"] = lr
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, opt, loss_fn, device, True)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, opt, loss_fn, device, False)
        print(f"{name} epoch {epoch} lr {lr:.6f} train {tr_loss:.4f} {tr_acc:.4f} {tr_f1:.4f} val {va_loss:.4f} {va_acc:.4f} {va_f1:.4f}")
        torch.save({"model": name, "labels": LABELS, "state": model.state_dict(), "epoch": epoch, "val_f1": va_f1, "space": args.space}, out / "last.pt")
        if va_f1 >= best:
            best = va_f1
            torch.save({"model": name, "labels": LABELS, "state": model.state_dict(), "epoch": epoch, "val_f1": va_f1, "space": args.space}, out / "best.pt")
    print(name, "best_macro_f1", f"{best:.4f}", out / "best.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--save", default="action_models/runs")
    p.add_argument("--model", default="all", choices=["all", *MODELS])
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--pretrain", default="")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--space", default="auto", choices=["auto", "2d", "3d"])
    args = p.parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    joints, scores, lengths, labels, subjects = load_clips(args.data)
    if args.space == "auto":
        step = max(1, len(lengths) // 20)
        zs = [float(np.abs(joints[i, : max(1, int(lengths[i])), :, 2]).mean()) for i in range(0, len(lengths), step)]
        args.space = "3d" if zs and float(np.mean(zs)) > 1e-3 else "2d"
    print("space", args.space)
    names = [args.model] if args.model != "all" else list(MODELS)
    held = sorted({int(s) for s in subjects if int(s) % 5 == 0 and int(s) > 0})
    print("val subjects", held)
    for i, name in enumerate(LABELS):
        print(name, int((labels == i).sum()))
    for name in names:
        fit(name, args, joints, scores, lengths, labels, subjects, device)


if __name__ == "__main__":
    main()
