import argparse

import cv2
import numpy as np

from action_label.export import append_tests
from action_label.scan import CLASSES, CN, build, in_skip, save_marks
from action_label.text import put_cn

_COLORS = {
    "forehand": (0, 180, 255),
    "backhand": (255, 180, 0),
    "serve": (0, 0, 255),
    "volley": (0, 220, 0),
    "smash": (180, 0, 255),
}


def _read(cap, fid, pos):
    if pos != fid:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ok, frame = cap.read()
    return ok, frame, fid + 1


def _jump(hits, fid, step):
    if step > 0:
        nxt = [h for h in hits if h > fid]
        return nxt[0] if nxt else hits[-1]
    prv = [h for h in hits if h < fid]
    return prv[-1] if prv else hits[0]


def _step(fid, step, total, ranges):
    nxt = fid + step
    while 0 <= nxt < total and in_skip(nxt, ranges):
        nxt += step
    if nxt < 0 or nxt >= total:
        return fid
    return nxt


def _counts(labels):
    c = {k: 0 for k in CLASSES}
    for v in labels.values():
        if v in c:
            c[v] += 1
    return c


def _draw(frame, marks, fid, scale, toast):
    view = frame
    if scale != 1:
        view = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    h, w = view.shape[:2]
    hits = marks["hits"]
    lab = (marks.get("labels") or {}).get(str(fid), "")
    idx = hits.index(fid) + 1 if fid in hits else 0
    name = CN.get(lab, "未标")
    if fid not in hits:
        name = name + " 校正"
    color = _COLORS.get(lab, (255, 255, 255))
    counts = _counts(marks.get("labels") or {})
    count_txt = "  ".join(f"{CN[k]} {counts[k]}" for k in CLASSES)
    items = [(k, CN[k]) for k in CLASSES]
    items += [("clear", "清除"), ("back", "上一帧"), ("fwd", "下一帧"), ("prev", "上一击"), ("next", "下一击"), ("export", "生成测试集")]
    rows = []
    row = []
    x = 12
    for key, title in items:
        tw = 168 if key == "export" else 108
        if row and x + tw > w - 8:
            rows.append(row)
            row = []
            x = 12
        row.append((x, key, title, tw))
        x += tw + 8
    if row:
        rows.append(row)
    bar = np.zeros((64 + 46 * len(rows), w, 3), np.uint8)
    canvas = np.vstack([view, bar])
    put_cn(canvas, f"击球 {idx}/{len(hits)}   帧 {fid}   {name}", (16, h + 28), color, 0.8)
    put_cn(canvas, count_txt, (16, h + 56), (255, 255, 255), 0.65)
    if toast:
        put_cn(canvas, toast, (16, 36), (0, 255, 255), 0.8)
    buttons = []
    for r, row in enumerate(rows):
        y0 = h + 64 + r * 46
        for x, key, title, tw in row:
            bg = _COLORS.get(key, (40, 40, 40))
            if key == lab:
                bg = _COLORS[key]
            cv2.rectangle(canvas, (x, y0), (x + tw, y0 + 40), bg, -1)
            put_cn(canvas, title, (x + 14, y0 + 30), (255, 255, 255), 0.6)
            buttons.append((x, y0, x + tw, y0 + 40, key))
    return canvas, buttons


def _apply(marks, fid, key):
    labels = marks.setdefault("labels", {})
    if key == "clear":
        labels.pop(str(fid), None)
        if marks.get("last") == fid:
            left = [int(k) for k in labels]
            marks["last"] = max(left) if left else (marks["hits"][0] if marks["hits"] else None)
        return
    if key in CLASSES:
        labels[str(fid)] = key
        marks["last"] = fid


def run(video, ball, out, rescan):
    marks = build(video, ball, rescan=rescan)
    hits = marks["hits"]
    if not hits:
        raise SystemExit("跳过无球场片段后没有击球帧")
    cap = cv2.VideoCapture(video)
    fid = int(marks["last"]) if marks.get("last") is not None else hits[0]
    pos = None
    toast = ""
    win = "label " + video
    buttons = []
    clicked = {"key": None}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x1, y1, x2, y2, key in buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                clicked["key"] = key
                break

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        ok, frame, pos = _read(cap, fid, pos)
        if not ok:
            break
        scale = min(1.0, 1280.0 / max(frame.shape[1], 1))
        canvas, buttons = _draw(frame, marks, fid, scale, toast)
        cv2.imshow(win, canvas)
        key = cv2.waitKeyEx(30)
        action = clicked["key"]
        clicked["key"] = None
        code = key & 0xFF if key not in (-1, 0) else -1
        if key in (-1, 0) and action is None:
            continue
        if key == 27 or code == 27:
            break
        if action is None and (key in (2424832, 65361) or code == ord("q")):
            action = "back"
        elif action is None and (key in (2555904, 65363) or code == ord("e")):
            action = "fwd"
        elif action is None and code == ord("a"):
            action = "prev"
        elif action is None and code == ord("d"):
            action = "next"
        elif action is None and code == ord("0"):
            action = "clear"
        elif action is None and code == ord("g"):
            action = "export"
        elif action is None and ord("1") <= code <= ord("5"):
            action = CLASSES[code - ord("1")]
        if action in ("prev", "next"):
            labeled = [int(k) for k in (marks.get("labels") or {})]
            fid = _jump(sorted(set(hits) | set(labeled)), fid, -1 if action == "prev" else 1)
            toast = ""
        elif action in ("back", "fwd"):
            fid = _step(fid, -1 if action == "back" else 1, int(marks["total"]), marks.get("skip") or [])
            toast = ""
        elif action == "export":
            save_marks(video, marks)
            toast = "正在生成"
            cv2.imshow(win, _draw(frame, marks, fid, scale, toast)[0])
            cv2.waitKey(1)
            added, skipped = append_tests(video, marks, out)
            toast = f"新增 {added}，已有 {skipped}"
        elif action in CLASSES or action == "clear":
            _apply(marks, fid, action)
            save_marks(video, marks)
            toast = ""
    save_marks(video, marks)
    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--ball", default="")
    p.add_argument("--out", default="action_label/data/test.npz")
    p.add_argument("--rescan", action="store_true")
    args = p.parse_args()
    run(args.video, args.ball, args.out, args.rescan)


if __name__ == "__main__":
    main()
