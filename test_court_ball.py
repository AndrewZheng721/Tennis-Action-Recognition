"""联合测试：球场关键点 + 网球轨迹。

用法：
    python test_court_ball.py --video 你的视频.mp4 --out outputs/试跑1

会生成：
    court_keypoints.json
    ball_tracking.json
    overlay.mp4          球场线 + 球轨迹叠在同一段视频上
    overlay_first.jpg    第一帧截图，方便快速看球场点准不准

权重（放到 Tennis-3D-Demo/weights/）：
    court_heatmap.pth     球场热力图
        https://drive.google.com/file/d/1f-Co64ehgq4uddcQm1aFBDtbnyZhQvgG/view
    tracknet.pth          网球 TrackNet（默认，高位小球）
        https://huggingface.co/vishnushenoy09/tracknet-v1-tennis/resolve/main/tracknet_weights.pth
    tracknet_v4.pth       可选，V4 Type A 的 PyTorch 权重
    yolo5_last.pt         YOLO 兜底
"""

import argparse
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

from src.ball.tracknet_tracker import create_ball_tracker, default_ball_weights
from src.court.court_line_detector import (
    CourtLineDetector,
    ball_on_singles_line,
    choose_sample_ids,
    read_frame_at,
)
from src.score.cntext import put_cn, zone_cn
from src.score.match import infer_server, play_match
from src.score.pipeline import analyze_score
from src.score.players import PlayerTracker, default_person_weights, draw_players, lift_players
from src.score.traj3d import reconstruct_ball_3d
from src.score.viz3d import write_traj3d_video


def parse_args():
    parser = argparse.ArgumentParser(description="球场+网球联合测试")
    parser.add_argument("--video", required=True, help="测试视频路径")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument(
        "--heatmap-weights",
        default="weights/court_heatmap.pth",
        help="TennisCourtDetector 热力图权重",
    )
    parser.add_argument(
        "--court-weights",
        default="weights/keypoints_model.pth",
    )
    parser.add_argument("--ball-weights", default=None)
    parser.add_argument(
        "--ball-backend",
        default="auto",
        choices=["auto", "tracknet", "yolo"],
    )
    parser.add_argument(
        "--coco-sports-ball",
        action="store_true",
        help="没有网球专用权重时，用通用 YOLO 的 sports ball",
    )
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--court-samples", type=int, default=5)
    parser.add_argument(
        "--court-redetect",
        type=int,
        default=30,
        help="每隔多少帧重新跑一次球场热力图，中间帧跟镜头",
    )
    parser.add_argument("--skip-ball", action="store_true", help="只测球场")
    parser.add_argument("--skip-court", action="store_true", help="只测球")
    parser.add_argument("--skip-score", action="store_true")
    parser.add_argument("--skip-3d", action="store_true")
    parser.add_argument("--skip-pose", action="store_true")
    parser.add_argument("--pose-weights", default=None, help="person 检测权重，默认 yolo26m.pt")
    parser.add_argument("--bounce-weights", default=None)
    parser.add_argument("--ablation", action="store_true", help="四个姿态模型加球拍位置对照")
    parser.add_argument("--action", action="store_true", help="ViTPose 骨架并判断准备/正手/反手/发球/截击/高压")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames is not None:
        total = min(total, args.max_frames)

    print("video:", args.video)
    print("size:", width, "x", height, "fps:", fps, "frames:", total)

    detection = None
    if not args.skip_court:
        if not os.path.isfile(args.heatmap_weights):
            raise FileNotFoundError(
                f"找不到 {args.heatmap_weights}\n"
                "请下载 https://drive.google.com/file/d/1f-Co64ehgq4uddcQm1aFBDtbnyZhQvgG/view\n"
                "保存为 weights/court_heatmap.pth"
            )
        court_detector = CourtLineDetector(
            model_path=args.court_weights if os.path.isfile(args.court_weights) else None,
            heatmap_path=args.heatmap_weights,
        )
        sample_ids = choose_sample_ids(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), args.court_samples)
        print("court sample frames:", sample_ids)
        detection = court_detector.predict_video_sampled(
            read_frame_fn=lambda fid: read_frame_at(cap, fid),
            sample_ids=sample_ids,
        )
        court_json = {
            "video": args.video,
            "width": width,
            "height": height,
            "fps": float(fps),
            "sample_frame_ids": sample_ids,
            "detection": detection.to_json(),
        }
        with open(os.path.join(args.out, "court_keypoints.json"), "w", encoding="utf-8") as f:
            json.dump(court_json, f, ensure_ascii=False, indent=2)
        print("court:", detection.method, detection.quality_ok, detection.quality_reason)
        if not detection.quality_ok:
            print("球场质量告警：水平/半场机位不要微调当前 ResNet，应换模型。")
    else:
        court_detector = None

    filled = None
    shot_frames = []
    court_dets = []
    pose_lifted = []
    player_tracker = None
    ablation = None
    pose_marks = None
    actions = None
    action_kpts = None
    if not args.skip_pose:
        pose_weights = args.pose_weights or default_person_weights()
        if pose_weights:
            print("person:", pose_weights)
            player_tracker = PlayerTracker(
                pose_weights, conf=0.15, imgsz=max(1280, args.imgsz)
            )
            player_tracker.reset()
        else:
            print("person: missing yolo26m.pt, skip")
    if not args.skip_ball:
        ball_weights = args.ball_weights
        ball_backend = args.ball_backend
        if not ball_weights:
            ball_weights, guessed = default_ball_weights()
            if ball_backend == "auto":
                ball_backend = guessed
        if not os.path.isfile(ball_weights):
            raise FileNotFoundError(
                f"找不到 {ball_weights}\n"
                "TrackNet: https://huggingface.co/vishnushenoy09/tracknet-v1-tennis/resolve/main/tracknet_weights.pth\n"
                "保存为 weights/tracknet.pth"
            )
        print("ball:", ball_backend, ball_weights)
        ball_tracker = create_ball_tracker(
            ball_weights,
            backend=ball_backend,
            conf=args.conf,
            imgsz=args.imgsz,
            coco_sports_ball=args.coco_sports_ball,
        )
        ball_tracker.reset()
        if detection is not None and hasattr(ball_tracker, "set_court"):
            ball_tracker.set_court(detection.keypoints_xy)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        raw = []
        court_dets = []
        pose_raw = []
        prev_gray = None
        live = detection
        with tqdm(total=total, desc="detect ball") as pbar:
            n = 0
            while n < total:
                ok, frame = cap.read()
                if not ok:
                    break
                if court_detector is not None:
                    prev_gray, live = court_detector.track_frame(
                        frame, n, prev_gray, live, redetect_every=args.court_redetect
                    )
                    court_dets.append(live)
                raw.append(ball_tracker.detect_frame(frame))
                if player_tracker is not None:
                    pose_raw.append(player_tracker.detect(frame, live))
                n += 1
                pbar.update(1)
        filled = ball_tracker.interpolate_ball_positions(raw)
        shot_frames = ball_tracker.get_ball_shot_frames(filled, fps=fps)
        payload = ball_tracker.to_json(filled, shot_frames, fps=fps)
        payload["video"] = args.video
        payload["backend"] = getattr(ball_tracker, "kind", ball_backend)
        payload["raw_detect_count"] = sum(1 for d in raw if 1 in d)
        payload["filled_count"] = sum(1 for d in filled if 1 in d)
        with open(os.path.join(args.out, "ball_tracking.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("ball raw/filled:", payload["raw_detect_count"], payload["filled_count"], "/", len(raw))
        print("shot_frames:", shot_frames)
        if player_tracker is not None:
            cam = None
            for i, pl in enumerate(pose_raw):
                det = court_dets[i] if i < len(court_dets) else None
                lifted, cam = lift_players(pl, det, (height, width), cam)
                pose_lifted.append(lifted)
            with open(os.path.join(args.out, "players.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"fps": float(fps), "frames": [{"frame_id": i, "players": p} for i, p in enumerate(pose_lifted)]},
                    f,
                    ensure_ascii=False,
                )
            n_near = sum(1 for fr in pose_lifted if any(p.get("side") == "near" for p in fr))
            n_far = sum(1 for fr in pose_lifted if any(p.get("side") == "far" for p in fr))
            print("person frames near/far:", n_near, n_far, "/", len(pose_lifted))
        if args.action and pose_lifted:
            from src.score.action import LABELS, run_actions

            actions, action_kpts = run_actions(cap, pose_lifted)
            counts = {k: 0 for k in LABELS}
            for row in actions:
                for lab in row.values():
                    counts[lab] = counts.get(lab, 0) + 1
            with open(os.path.join(args.out, "actions.json"), "w", encoding="utf-8") as f:
                json.dump({"labels": list(LABELS), "counts": counts, "frames": actions}, f, ensure_ascii=False)
            print("action:", counts)
        score = None
        if not args.skip_score:
            score = analyze_score(
                filled,
                court_dets,
                fps,
                args.bounce_weights,
                (height, width),
                players=pose_lifted or None,
                shot_frames=shot_frames,
            )
            if court_detector is not None and score and score["bounces"]:
                n_ok = 0
                for b in score["bounces"]:
                    fid = int(b["frame_id"])
                    if fid < 0 or fid >= len(court_dets):
                        continue
                    frame = read_frame_at(cap, fid)
                    if frame is None:
                        continue
                    try:
                        det = court_detector.predict(frame, frame_id=fid, fast=False)
                    except RuntimeError:
                        continue
                    if det.quality_ok:
                        court_dets[fid] = det
                        n_ok += 1
                print("bounce court redetect:", n_ok, "/", len(score["bounces"]))
                score = analyze_score(
                    filled,
                    court_dets,
                    fps,
                    args.bounce_weights,
                    (height, width),
                    players=pose_lifted or None,
                    shot_frames=shot_frames,
                )
                n_line = 0
                for b in score["bounces"]:
                    if b.get("in_singles"):
                        continue
                    fid = int(b["frame_id"])
                    uv = b.get("image_xy")
                    det = court_dets[fid] if 0 <= fid < len(court_dets) else None
                    frame = read_frame_at(cap, fid)
                    if det is None or frame is None or uv is None:
                        continue
                    if not ball_on_singles_line(frame, det.keypoints_xy, uv):
                        continue
                    b["in_singles"] = True
                    side = b.get("side") or ("far" if (b.get("xyz") or [0, 0])[1] >= 0 else "near")
                    b["rally_zone"] = "far_in" if side == "far" else "near_in"
                    b["side"] = side
                    n_line += 1
                print("line calls flipped to in:", n_line)
            server = infer_server(pose_lifted, filled, score["bounces"])
            score["match"] = play_match(
                score["bounces"],
                score.get("hits"),
                server=server,
                confirm=max(45, int(round(1.5 * fps))),
                n_frames=total,
            )
            with open(os.path.join(args.out, "score.json"), "w", encoding="utf-8") as f:
                json.dump(score, f, ensure_ascii=False, indent=2)
            print("server:", server, "bounces:", score["num_bounces"], "points:", len(score["match"]["points"]), score["match"]["final"])
            if args.ablation:
                from src.score.contact import run_ablation

                ablation, pose_marks = run_ablation(
                    cap,
                    filled,
                    pose_lifted,
                    score["bounces"],
                    score.get("hits"),
                    server,
                    max(45, int(round(1.5 * fps))),
                    total,
                    args.out,
                )
        traj3d = None
        if not args.skip_3d:
            traj3d = reconstruct_ball_3d(
                filled,
                court_dets,
                fps,
                (height, width),
                args.bounce_weights,
                bounce_ids=[b["frame_id"] for b in score["bounces"]] if score else None,
            )
            with open(os.path.join(args.out, "ball_3d.json"), "w", encoding="utf-8") as f:
                json.dump(traj3d, f, ensure_ascii=False, indent=2)
            print("3d frames:", sum(1 for r in traj3d["frames"] if r["xyz"]), "/", len(traj3d["frames"]))
    else:
        ball_tracker = None
        score = None
        traj3d = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    overlay_path = os.path.join(args.out, "overlay.mp4")
    writer = cv2.VideoWriter(
        overlay_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    mode_writers = {}
    compare_writer = None
    if ablation:
        for mode in ablation["modes"]:
            mode_writers[mode] = cv2.VideoWriter(
                os.path.join(args.out, f"overlay_{mode}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
        cols = 2
        compare_rows = (len(ablation["modes"]) + cols - 1) // cols
        compare_writer = cv2.VideoWriter(
            os.path.join(args.out, "overlay_compare.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width // 2 * cols, height // 2 * compare_rows),
        )
    trail = []
    shot_set = set(shot_frames)
    bounce_map = {}
    bounce_list = []
    last_event = None
    last_event_fid = -999
    if score:
        bounce_list = score["bounces"]
        bounce_map = {b["frame_id"]: b for b in bounce_list}
    first_saved = False
    frame_id = 0
    prev_gray = None
    live = None
    with tqdm(total=total, desc="write overlay") as pbar:
        while frame_id < total:
            ok, frame = cap.read()
            if not ok:
                break
            vis = frame
            if court_detector is not None:
                prev_gray, live = court_detector.track_frame(
                    frame,
                    frame_id,
                    prev_gray,
                    live,
                    redetect_every=args.court_redetect,
                )
                vis = court_detector.draw(vis, live)
            if frame_id < len(pose_lifted):
                vis = draw_players(vis, pose_lifted[frame_id])
            if actions is not None and frame_id < len(actions):
                from src.score.action import draw_actions

                vis = draw_actions(
                    vis,
                    action_kpts[frame_id] if action_kpts is not None and frame_id < len(action_kpts) else None,
                    actions[frame_id],
                )
            box = None
            if filled is not None and frame_id < len(filled):
                box = filled[frame_id].get(1)
                if box:
                    trail.append(
                        ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
                    )
                elif trail and trail[-1] is not None:
                    trail.append(None)
                trail = trail[-36:]
                vis = ball_tracker.draw_frame(
                    vis, box, trail, frame_id, is_shot=frame_id in shot_set
                )
                for b in bounce_list:
                    if b["frame_id"] > frame_id or not b.get("image_xy"):
                        continue
                    px, py = int(b["image_xy"][0]), int(b["image_xy"][1])
                    color = (0, 255, 0) if b.get("in_singles") else (0, 0, 255)
                    thick = 3 if b["frame_id"] == frame_id else 2
                    cv2.circle(vis, (px, py), 12, color, thick)
                    cv2.drawMarker(vis, (px, py), color, cv2.MARKER_CROSS, 16, 2)
                    cv2.putText(
                        vis,
                        f"#{b['frame_id']}",
                        (px + 10, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )
                if frame_id in bounce_map:
                    b = bounce_map[frame_id]
                    serve = b.get("serve_zone") or "-"
                    rally = b.get("rally_zone") or "-"
                    last_event = f"落点  发球 {zone_cn(serve)}  回合 {zone_cn(rally)}"
                    last_event_fid = frame_id
                if last_event and frame_id - last_event_fid <= 45:
                    put_cn(vis, last_event, (20, 150), (0, 255, 255), 0.85, 2)
                if score and score.get("match") and ablation is None:
                    nxt = next((p for p in score["match"]["points"] if p["frame_id"] > frame_id), None)
                    line = nxt["before"] if nxt else score["match"]["final"]
                    mark = nxt["tag"] if nxt else ""
                    put_cn(vis, f"{line}  {mark}".strip(), (20, 78), (0, 255, 255), 0.7, 2)
            else:
                cv2.putText(
                    vis,
                    f"Frame: {frame_id}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
            if not first_saved:
                cv2.imwrite(os.path.join(args.out, "overlay_first.jpg"), vis)
                first_saved = True
            writer.write(vis)
            if mode_writers:
                panels = []
                cell = (width // 2, height // 2)
                for mode, mode_writer in mode_writers.items():
                    panel = vis.copy()
                    row = ablation["modes"][mode]
                    nxt = next((p for p in row["match"]["points"] if p["frame_id"] > frame_id), None)
                    line = nxt["before"] if nxt else row["final"]
                    mark = nxt["tag"] if nxt else ""
                    put_cn(panel, f"{mode}  {line}  {mark}".strip(), (20, 78), (0, 255, 255), 0.7, 2)
                    for side, wrist in (pose_marks.get(mode, {}).get(frame_id) or {}).items():
                        color = (0, 255, 0) if wrist[2] else (0, 255, 255)
                        cv2.circle(panel, (int(wrist[0]), int(wrist[1])), 10, color, 2)
                        for pt in wrist[3] if len(wrist) > 3 else []:
                            cv2.circle(panel, (int(pt[0]), int(pt[1])), 4, color, -1)
                    mode_writer.write(panel)
                    panels.append(cv2.resize(panel, cell))
                blank = np.zeros((cell[1], cell[0], 3), np.uint8)
                while len(panels) % 2:
                    panels.append(blank)
                strips = [cv2.hconcat(panels[i : i + 2]) for i in range(0, len(panels), 2)]
                compare_writer.write(cv2.vconcat(strips))
            frame_id += 1
            pbar.update(1)

    cap.release()
    writer.release()
    for mode_writer in mode_writers.values():
        mode_writer.release()
    if compare_writer is not None:
        compare_writer.release()
        compare_path = os.path.join(args.out, "contact_compare.csv")
        with open(compare_path, "w", encoding="utf-8", newline="") as f:
            f.write("mode,near,far,points,final,reasons,video\n")
            for mode, row in ablation["modes"].items():
                reasons = " ".join(row["reasons"])
                final = row["final"].replace(",", " ")
                f.write(
                    f"{mode},{row['contact_frames']['near']},{row['contact_frames']['far']},"
                    f"{row['points']},{final},{reasons},overlay_{mode}.mp4\n"
                )
        print("compare:", compare_path)
        print("overlay_compare:", os.path.join(args.out, "overlay_compare.mp4"))
        for mode in ablation["modes"]:
            print("overlay:", os.path.join(args.out, f"overlay_{mode}.mp4"))
    print("overlay:", overlay_path)
    print("preview:", os.path.join(args.out, "overlay_first.jpg"))
    if traj3d is not None:
        p3 = os.path.join(args.out, "overlay_3d.mp4")
        prev3 = os.path.join(args.out, "overlay_3d_first.jpg")
        write_traj3d_video(
            traj3d, p3, prev3, score["bounces"] if score else None, pose_lifted
        )
        print("overlay_3d:", p3)


if __name__ == "__main__":
    main()
