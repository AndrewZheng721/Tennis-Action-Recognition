import numpy as np

LABELS = ("forehand", "backhand", "serve", "volley", "smash")
T = 64

_FOLDER = {
    "foreflat": 0,
    "forehandflat": 0,
    "foreopen": 0,
    "forehandopenstands": 0,
    "forehandopenstance": 0,
    "fslice": 0,
    "forehandslice": 0,
    "backhand": 1,
    "backhand2hands": 1,
    "backhand2h": 1,
    "bslice": 1,
    "backhandslice": 1,
    "serflat": 2,
    "flatservice": 2,
    "serkick": 2,
    "kickservice": 2,
    "serslice": 2,
    "sliceservice": 2,
    "fvolley": 3,
    "forehandvolley": 3,
    "bvolley": 3,
    "backhandvolley": 3,
    "smash": 4,
}


def folder_label(name):
    key = "".join(ch for ch in name.lower() if ch.isalnum())
    return _FOLDER.get(key)


def frame_index(n, train):
    length = T
    if n >= length:
        if train:
            span = int(round(n * np.random.uniform(0.5, 1.0)))
            span = min(n, max(length, span))
            start = 0 if span == n else int(np.random.randint(0, n - span + 1))
            idx = np.linspace(start, start + span - 1, length)
        else:
            idx = np.linspace(0, n - 1, length)
    else:
        idx = np.linspace(0, max(n - 1, 0), length)
    return np.clip(np.round(idx).astype(np.int64), 0, max(n - 1, 0))


def sample_norm(seq, score, train):
    idx = frame_index(len(seq), train)
    xy = seq[idx, :, :2].astype(np.float32).copy()
    valid = score[idx].astype(np.float32) >= 0.3
    both = valid[:, 11] & valid[:, 12]
    center = np.zeros(2, np.float32)
    if both.any():
        center = np.median((xy[both, 11] + xy[both, 12]) * 0.5, axis=0)
    else:
        pts = xy.reshape(-1, 2)[valid.reshape(-1)]
        if len(pts):
            center = np.median(pts, axis=0)
    xy -= center
    use = both & valid[:, 5] & valid[:, 6]
    if use.any():
        torso = np.linalg.norm(xy[use][:, 5:7].mean(1) - xy[use][:, 11:13].mean(1), axis=-1)
        scale = float(np.median(torso))
    else:
        scale = float(np.linalg.norm(xy.reshape(-1, 2), axis=-1).mean()) + 1e-3
    xy /= max(scale, 1e-3)
    xy[~valid] = 0
    if train:
        xy += np.random.randn(*xy.shape).astype(np.float32) * 0.01
    out = np.zeros((T, 17, 3), np.float32)
    out[:, :, :2] = xy
    return out


def sample_norm3d(seq, score, train):
    idx = frame_index(len(seq), train)
    xyz = seq[idx].astype(np.float32).copy()
    valid = score[idx].astype(np.float32) >= 0.3
    both = valid[:, 11] & valid[:, 12]
    center = np.zeros(3, np.float32)
    if both.any():
        center = np.median((xyz[both, 11] + xyz[both, 12]) * 0.5, axis=0)
    else:
        pts = xyz.reshape(-1, 3)[valid.reshape(-1)]
        if len(pts):
            center = np.median(pts, axis=0)
    xyz -= center
    use = both & valid[:, 5] & valid[:, 6]
    if use.any():
        torso = np.linalg.norm(xyz[use][:, 5:7].mean(1) - xyz[use][:, 11:13].mean(1), axis=-1)
        scale = float(np.median(torso))
    else:
        scale = float(np.linalg.norm(xyz.reshape(-1, 3), axis=-1).mean()) + 1e-3
    xyz /= max(scale, 1e-3)
    xyz[~valid] = 0
    if train:
        xyz += np.random.randn(*xyz.shape).astype(np.float32) * 0.01
    return xyz
