import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from action_models.common import LABELS, folder_label
from action_models.data import save_clips
from action_models.pose import load_person, load_vitpose, person_box, pose_person

_SUB = re.compile(r"p(\d+)", re.I)


def rgb_root(path):
    path = Path(path)
    if any(folder_label(p.name) is not None for p in path.iterdir() if p.is_dir()):
        return path
    for child in path.iterdir():
        if child.is_dir() and child.name.lower() == "video_rgb":
            return child
    return path


def subject_of(name):
    m = _SUB.search(name)
    return int(m.group(1)) if m else 0


def read_clip(cap, pose, det, limit=128):
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    if n > limit:
        idx = np.linspace(0, n - 1, limit).round().astype(int)
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    else:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if len(frames) > limit:
            idx = np.linspace(0, len(frames) - 1, limit).round().astype(int)
            frames = [frames[i] for i in idx]
    if len(frames) < 8:
        return None, None
    joints = np.zeros((len(frames), 17, 3), np.float32)
    scores = np.zeros((len(frames), 17), np.float32)
    for i, frame in enumerate(frames):
        box = person_box(det, frame)
        kpts, sc = pose_person(pose, frame, box)
        joints[i, :, :2] = kpts
        scores[i] = sc
    if int(((scores >= 0.3).sum(axis=1) >= 8).sum()) < 8:
        return None, None
    return joints, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="action_models/data/thetis.npz")
    p.add_argument("--pose-weights", default=None)
    args = p.parse_args()
    root = rgb_root(Path(args.root))
    pose = load_vitpose()
    det = load_person(args.pose_weights)
    seqs, scs, labels, subjects = [], [], [], []
    files = [f for f in root.rglob("*") if f.suffix.lower() in {".avi", ".mp4", ".mov"}]
    files.sort()
    if not files:
        raise SystemExit(f"没有视频: {root}")
    for path in tqdm(files, desc="vitpose"):
        lab = folder_label(path.parent.name)
        if lab is None:
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            continue
        joints, scores = read_clip(cap, pose, det)
        cap.release()
        if joints is None:
            continue
        seqs.append(joints)
        scs.append(scores)
        labels.append(lab)
        subjects.append(subject_of(path.name))
    if not seqs:
        raise SystemExit(f"没有可用片段: {root}")
    t = max(len(s) for s in seqs)
    n = len(seqs)
    joints = np.zeros((n, t, 17, 3), np.float32)
    scores = np.zeros((n, t, 17), np.float32)
    lengths = np.zeros(n, np.int32)
    for i, (js, ss) in enumerate(zip(seqs, scs)):
        lengths[i] = len(js)
        joints[i, : len(js)] = js
        scores[i, : len(ss)] = ss
    labels = np.asarray(labels, np.int64)
    subjects = np.asarray(subjects, np.int32)
    save_clips(args.out, joints, scores, lengths, labels, subjects)
    print(args.out, n)
    for i, name in enumerate(LABELS):
        print(name, int((labels == i).sum()))


if __name__ == "__main__":
    main()
