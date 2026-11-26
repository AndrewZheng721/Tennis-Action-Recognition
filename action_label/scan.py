import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("forehand", "backhand", "serve", "volley", "smash")
CN = {"forehand": "正手", "backhand": "反手", "serve": "发球", "volley": "截击", "smash": "高压"}


def marks_path(video):
    stem = Path(video).stem
    path = Path("action_label") / "marks" / f"{stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_marks(video):
    path = marks_path(video)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if Path(data.get("video", "")).name != Path(video).name:
        return None
    return data


def save_marks(video, data):
    path = marks_path(video)
    data["video"] = str(Path(video).resolve())
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def in_skip(fid, ranges):
    for a, b in ranges:
        if a <= fid < b:
            return True
    return False


def fix_flicker(flags):
    out = []
    n = len(flags)
    for i, ok in enumerate(flags):
        if ok:
            out.append(True)
            continue
        prev = flags[i - 1] if i else False
        nxt = flags[i + 1] if i + 1 < n else False
        out.append(bool(prev and nxt))
    return out


def skip_ranges(samples, total):
    if not samples or total <= 0:
        return [[0, total]]
    flags = fix_flicker([bool(ok) for _, ok in samples])
    bounds = [0]
    for i in range(len(samples) - 1):
        bounds.append((samples[i][0] + samples[i + 1][0]) // 2)
    bounds.append(total)
    ranges = []
    for i, ok in enumerate(flags):
        if ok:
            continue
        a, b = bounds[i], bounds[i + 1]
        if b > a:
            ranges.append([int(a), int(b)])
    return ranges


def thin(frames, gap):
    out = []
    for fid in sorted(int(x) for x in frames):
        if fid < 0:
            continue
        if not out or fid - out[-1] >= gap:
            out.append(fid)
    return out


def _shot_frames(frames, fps):
    ys = []
    for fr in frames:
        c = fr.get("center")
        ys.append(np.nan if not c else float(c[1]))
    y = np.asarray(ys, np.float32)
    if len(y) < 8:
        return []
    kernel = np.ones(5, np.float32) / 5
    valid = np.isfinite(y)
    filled = np.where(valid, y, 0)
    smooth = np.convolve(filled, kernel, mode="same")
    smooth[~valid] = np.nan
    dy = np.diff(smooth, prepend=np.nan)
    min_change = max(15, int(round(float(fps) * 0.83)))
    look = int(min_change * 1.2)
    hits = []
    for i in range(1, len(dy) - look):
        d0, d1 = dy[i], dy[i + 1]
        if not np.isfinite(d0) or not np.isfinite(d1):
            continue
        neg = d0 > 0 and d1 < 0
        pos = d0 < 0 and d1 > 0
        if not (neg or pos):
            continue
        change = 0
        for j in range(i + 1, i + look + 1):
            dj = dy[j]
            if not np.isfinite(dj):
                continue
            if (neg and dj < 0) or (pos and dj > 0):
                change += 1
        if change > min_change - 1:
            hits.append(i)
    return hits


def read_hits(path, fps):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data.get("hits"), list) and data["hits"]:
        hits = []
        for item in data["hits"]:
            hits.append(int(item["frame_id"] if isinstance(item, dict) else item))
        return hits
    if isinstance(data.get("shot_frames"), list) and data["shot_frames"]:
        return [int(x) for x in data["shot_frames"]]
    return _shot_frames(data.get("frames") or [], fps)


def find_ball(video, given):
    if given:
        path = Path(given)
        if path.is_dir():
            for name in ("score.json", "ball_tracking.json"):
                cand = path / name
                if cand.is_file():
                    return str(cand)
            raise SystemExit(f"没有 score.json 或 ball_tracking.json: {path}")
        if not path.is_file():
            raise SystemExit(f"找不到 {path}")
        return str(path)
    stem = Path(video).name
    roots = [Path(video).resolve().parent, Path.cwd() / "outputs"]
    score_hit = None
    ball_hit = None
    for root in roots:
        if not root.is_dir():
            continue
        for name in ("score.json", "ball_tracking.json"):
            for cand in root.rglob(name):
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                vid = str(data.get("video") or "")
                if not vid or Path(vid).name != stem:
                    continue
                if name == "score.json" and data.get("hits"):
                    score_hit = cand
                elif name == "ball_tracking.json" and (data.get("shot_frames") or data.get("frames")):
                    ball_hit = cand
    if score_hit:
        return str(score_hit)
    if ball_hit:
        return str(ball_hit)
    return None


def centers_of(path):
    if not path:
        return {}
    cand = Path(path)
    if cand.name != "ball_tracking.json":
        alt = cand.with_name("ball_tracking.json")
        cand = alt if alt.is_file() else cand
    if not cand.is_file():
        return {}
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out = {}
    for fr in data.get("frames") or []:
        c = fr.get("center")
        if c and len(c) >= 2:
            out[int(fr["frame_id"])] = (float(c[0]), float(c[1]))
    return out


def scan_court(video, stride):
    from src.court.court_line_detector import CourtLineDetector

    heat = "weights/court_heatmap.pth"
    if not Path(heat).is_file():
        raise SystemExit(f"找不到 {heat}")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"打不开 {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25)
    det = CourtLineDetector(heatmap_path=heat)
    samples = []
    fid = 0
    while fid < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, frame = cap.read()
        if not ok:
            break
        try:
            pred = det.predict(frame, frame_id=fid, fast=True)
            good = bool(pred.quality_ok)
        except RuntimeError:
            good = False
        samples.append([fid, int(good)])
        fid += stride
        if len(samples) % 20 == 0:
            print("court", samples[-1][0], "/", total)
    cap.release()
    return total, fps, samples


def build(video, ball, rescan=False):
    old = load_marks(video)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"打不开 {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25)
    cap.release()
    stride = max(1, int(round(fps * 0.5)))
    if old and not rescan and int(old.get("total", -1)) == total and old.get("samples"):
        samples = old["samples"]
        total = int(old["total"])
        fps = float(old.get("fps") or fps)
    else:
        total, fps, samples = scan_court(video, stride)
        save_marks(video, {
            "fps": fps,
            "total": total,
            "samples": samples,
            "skip": skip_ranges(samples, total),
            "hits": (old or {}).get("hits") or [],
            "labels": (old or {}).get("labels") or {},
            "last": (old or {}).get("last"),
            "ball": (old or {}).get("ball"),
        })
    ranges = skip_ranges(samples, total)
    ball_path = find_ball(video, ball) if ball else find_ball(video, "")
    if not ball_path and old and not rescan and old.get("ball") and Path(old["ball"]).is_file():
        ball_path = old["ball"]
    if not ball_path:
        from action_label.hits import scan_hits

        ball_path = scan_hits(video, ranges, fps, total)
    hits = [h for h in thin(read_hits(ball_path, fps), max(8, int(round(fps * 0.25)))) if not in_skip(h, ranges)]
    labels = {}
    if old:
        for k, v in (old.get("labels") or {}).items():
            fid_k = int(k)
            if v in CLASSES and 0 <= fid_k < total and not in_skip(fid_k, ranges):
                labels[str(fid_k)] = v
    last = old.get("last") if old else None
    usable = set(hits) | {int(k) for k in labels}
    if last not in usable:
        labeled = [int(k) for k in labels]
        last = max(labeled) if labeled else (hits[0] if hits else None)
    data = {
        "video": str(Path(video).resolve()),
        "fps": fps,
        "total": total,
        "samples": samples,
        "skip": ranges,
        "ball": ball_path,
        "hits": hits,
        "labels": labels,
        "last": last,
    }
    save_marks(video, data)
    print("skip ranges", len(ranges), "hits", len(hits), "labeled", len(labels))
    return data
