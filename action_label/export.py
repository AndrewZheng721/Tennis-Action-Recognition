from pathlib import Path

import cv2
import numpy as np

from action_label.scan import CLASSES, centers_of
from action_models.pose import load_person, load_vitpose, pose_person

WIN = 64


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _people(det, frame):
    h, w = frame.shape[:2]
    if det is None:
        return [np.array([w * 0.12, h * 0.02, w * 0.88, h * 0.98], np.float32)]
    pred = det.predict(frame, classes=[0], verbose=False, conf=0.25)
    boxes = pred[0].boxes
    if boxes is None or len(boxes) == 0:
        return [np.array([w * 0.12, h * 0.02, w * 0.88, h * 0.98], np.float32)]
    return [b.astype(np.float32) for b in boxes.xyxy.cpu().numpy()]


def _pick(boxes, target, prev):
    if prev is not None:
        ranked = max(boxes, key=lambda b: _iou(b, prev))
        if _iou(ranked, prev) >= 0.1:
            return ranked
    if target is not None:
        def dist(b):
            return (0.5 * (b[0] + b[2]) - target[0]) ** 2 + (0.5 * (b[1] + b[3]) - target[1]) ** 2

        return min(boxes, key=dist)
    return max(boxes, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


def _window(cap, hit, total):
    half = WIN // 2
    a = max(0, int(hit) - half + 1)
    b = min(total, a + WIN)
    a = max(0, b - WIN)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    frames = []
    fid = a
    while fid < b:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        fid += 1
    center = min(range(len(frames)), key=lambda i: abs(a + i - hit)) if frames else 0
    return a, frames, center


def _clip(pose, det, frames, center, ball):
    people = [_people(det, fr) for fr in frames]
    chosen = [None] * len(frames)
    chosen[center] = _pick(people[center], ball, None)
    for i in range(center - 1, -1, -1):
        chosen[i] = _pick(people[i], None, chosen[i + 1])
    for i in range(center + 1, len(frames)):
        chosen[i] = _pick(people[i], None, chosen[i - 1])
    joints = np.zeros((len(frames), 17, 3), np.float32)
    scores = np.zeros((len(frames), 17), np.float32)
    for i, (fr, box) in enumerate(zip(frames, chosen)):
        kpts, sc = pose_person(pose, fr, box)
        joints[i, :, :2] = kpts
        scores[i] = sc
    return joints, scores


def _pad(rows, scores, lengths, width):
    n = len(rows)
    joints = np.zeros((n, width, 17, 3), np.float32)
    sc = np.zeros((n, width, 17), np.float32)
    for i, (j, s) in enumerate(zip(rows, scores)):
        t = min(len(j), width)
        joints[i, :t] = j[:t]
        sc[i, :t] = s[:t]
        lengths[i] = min(int(lengths[i]), width)
    return joints, sc


def _load(path):
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=True)
    keys = z["keys"].astype(str) if "keys" in z.files else np.array([], dtype=str)
    return {
        "joints": z["joints"],
        "scores": z["scores"],
        "lengths": z["lengths"],
        "labels": z["labels"],
        "subjects": z["subjects"],
        "keys": keys,
    }


def _save(path, pack):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        joints=pack["joints"],
        scores=pack["scores"],
        lengths=pack["lengths"],
        labels=pack["labels"],
        subjects=pack["subjects"],
        keys=np.array(pack["keys"], dtype=str),
    )


def append_tests(video, marks, out):
    labeled = [(int(k), v) for k, v in (marks.get("labels") or {}).items() if v in CLASSES]
    labeled.sort()
    if not labeled:
        print("没有已标注的击球")
        return 0, 0
    path = Path(out)
    old = _load(path)
    have = {}
    if old is not None:
        for i, key in enumerate(old["keys"].astype(str).tolist()):
            have[key] = i
    stem = Path(video).stem
    todo = []
    changed = 0
    for fid, lab in labeled:
        key = f"{stem}:{fid}"
        idx = have.get(key)
        if idx is None:
            todo.append((fid, lab))
        elif int(old["labels"][idx]) != CLASSES.index(lab):
            old["labels"][idx] = CLASSES.index(lab)
            changed += 1
    if changed and not todo:
        _save(path, old)
        print("更新标签", changed)
        return 0, len(labeled)
    if not todo:
        print("没有新片段")
        return 0, len(labeled)
    pose = load_vitpose()
    det = load_person(None)
    centers = centers_of(marks.get("ball"))
    cap = cv2.VideoCapture(video)
    rows, scs, lengths, labs, keys = [], [], [], [], []
    total = int(marks["total"])
    for fid, lab in todo:
        a, frames, center = _window(cap, fid, total)
        if len(frames) < 8:
            continue
        joints, scores = _clip(pose, det, frames, center, centers.get(fid))
        rows.append(joints)
        scs.append(scores)
        lengths.append(len(frames))
        labs.append(CLASSES.index(lab))
        keys.append(f"{stem}:{fid}")
        print("clip", fid, lab, a)
    cap.release()
    if not rows:
        if changed and old is not None:
            _save(path, old)
        print("没有新片段")
        return 0, len(labeled) - len(todo)
    width = max([r.shape[0] for r in rows] + ([old["joints"].shape[1]] if old is not None else []))
    lengths = np.asarray(lengths, np.int32)
    joints, scores = _pad(rows, scs, lengths, width)
    labels = np.asarray(labs, np.int64)
    subjects = np.zeros(len(rows), np.int32)
    key_arr = np.asarray(keys, dtype=str)
    if old is not None:
        oj, os_ = _pad([old["joints"][i] for i in range(len(old["joints"]))], [old["scores"][i] for i in range(len(old["scores"]))], old["lengths"], width)
        joints = np.concatenate([oj, joints], axis=0)
        scores = np.concatenate([os_, scores], axis=0)
        lengths = np.concatenate([old["lengths"], lengths], axis=0)
        labels = np.concatenate([old["labels"], labels], axis=0)
        subjects = np.concatenate([old["subjects"], subjects], axis=0)
        key_arr = np.concatenate([old["keys"].astype(str), key_arr], axis=0)
    _save(path, {"joints": joints, "scores": scores, "lengths": lengths, "labels": labels, "subjects": subjects, "keys": key_arr})
    print(path, "added", len(rows), "total", len(key_arr))
    return len(rows), len(labeled) - len(todo)
