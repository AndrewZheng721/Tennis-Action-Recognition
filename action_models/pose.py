import os

_VITPOSE = "https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/coco/vitpose-b-coco.onnx"


def _preload_cudnn():
    import ctypes
    import glob

    roots = []
    try:
        import nvidia.cudnn as cudnn

        roots.extend(list(cudnn.__path__))
    except ImportError:
        pass
    try:
        import nvidia

        roots.extend(list(getattr(nvidia, "__path__", [])))
    except ImportError:
        pass
    paths = []
    for root in roots:
        paths.extend(glob.glob(os.path.join(root, "lib", "lib*.so*")))
        paths.extend(glob.glob(os.path.join(root, "*", "lib", "lib*.so*")))
    order = ("nvjitlink", "cudart", "cublas", "cufft", "curand", "cusparse", "cusolver", "nvrtc", "cudnn")

    def key(path):
        name = os.path.basename(path)
        for i, token in enumerate(order):
            if token in name:
                return (i, name)
        return (len(order), name)

    for path in sorted(set(paths), key=key):
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def load_vitpose():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    _preload_cudnn()
    from rtmlib import ViTPose

    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    kw = dict(onnx_model=_VITPOSE, model_input_size=(192, 256), to_openpose=False, backend="onnxruntime")
    try:
        return ViTPose(device=device, **kw)
    except Exception:
        if device == "cpu":
            raise
        return ViTPose(device="cpu", **kw)


def load_person(weights):
    cands = []
    if weights:
        cands.append(weights)
    cands.extend(("yolo26m.pt", os.path.join("weights", "yolo26m.pt"), "yolov8n.pt"))
    path = next((p for p in cands if p and os.path.isfile(p)), None)
    if path is None:
        return None
    from ultralytics import YOLO

    return YOLO(path)


def person_box(det, frame):
    h, w = frame.shape[:2]
    box = np_box(w, h)
    if det is None:
        return box
    pred = det.predict(frame, classes=[0], verbose=False, conf=0.25)
    boxes = pred[0].boxes
    if boxes is None or len(boxes) == 0:
        return box
    xyxy = boxes.xyxy.cpu().numpy()
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    return xyxy[int(area.argmax())].astype("float32")


def np_box(w, h):
    import numpy as np

    return np.array([w * 0.12, h * 0.02, w * 0.88, h * 0.98], dtype=np.float32)


def pose_person(model, frame, box):
    import numpy as np

    out = model(frame, np.asarray(box, dtype=np.float32).reshape(1, 4))
    if isinstance(out, (tuple, list)):
        kpts = np.asarray(out[0], dtype=np.float32)
        scores = None if len(out) < 2 else np.asarray(out[1], dtype=np.float32)
    else:
        kpts = np.asarray(out, dtype=np.float32)
        scores = None
    if kpts.ndim == 3:
        kpts = kpts[0]
    if scores is None:
        scores = np.ones((17,), np.float32)
    else:
        scores = scores.reshape(-1, scores.shape[-1])[0]
    kpts = kpts.reshape(17, -1)[:, :2]
    return kpts, scores[:17]
