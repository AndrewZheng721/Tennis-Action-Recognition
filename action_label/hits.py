import json
from pathlib import Path

import cv2


def cache_path(video):
    path = Path("action_label") / "marks" / f"{Path(video).stem}_ball.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def play_spans(ranges, total):
    spans = []
    cursor = 0
    for a, b in ranges:
        a = max(0, int(a))
        b = min(total, int(b))
        if cursor < a:
            spans.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < total:
        spans.append((cursor, total))
    return spans


def scan_hits(video, ranges, fps, total):
    from src.ball.tracknet_tracker import TrackNetBallTracker, default_ball_weights

    ft = Path("weights/tracknet_ft.pth")
    weights, backend = (str(ft), "tracknet") if ft.is_file() else default_ball_weights()
    if backend != "tracknet" or not Path(weights).is_file():
        raise SystemExit(f"找不到 TrackNet 权重: {weights}")
    tracker = TrackNetBallTracker(weights)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"打不开 {video}")
    positions = [{} for _ in range(total)]
    done = 0
    play = 0
    for a, b in play_spans(ranges, total):
        tracker.reset()
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for fid in range(a, b):
            ok, frame = cap.read()
            if not ok:
                break
            positions[fid] = tracker.detect_frame(frame)
            play += 1
            done += 1
            if done % 200 == 0:
                print("ball", fid, "/", total)
    cap.release()
    shots = [int(i) for i in tracker.get_ball_shot_frames(positions, fps=fps)]
    frames = []
    for fid, det in enumerate(positions):
        box = det.get(1) if det else None
        if not box:
            continue
        frames.append({"frame_id": fid, "center": [float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2]})
    path = cache_path(video)
    path.write_text(
        json.dumps({"video": str(Path(video).resolve()), "fps": float(fps), "shot_frames": shots, "frames": frames}, ensure_ascii=False),
        encoding="utf-8",
    )
    print("ball frames", play, "shots", len(shots), path)
    return str(path)
