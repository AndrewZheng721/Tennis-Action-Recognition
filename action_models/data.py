from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from action_models.common import sample_norm, sample_norm3d


def save_clips(path, joints, scores, lengths, labels, subjects):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        joints=joints,
        scores=scores,
        lengths=lengths,
        labels=labels,
        subjects=subjects,
    )


def load_clips(path):
    z = np.load(path)
    return z["joints"], z["scores"], z["lengths"], z["labels"], z["subjects"]


def split_subjects(subjects):
    subjects = np.asarray(subjects)
    val = np.array([i for i, s in enumerate(subjects) if int(s) % 5 == 0 and int(s) > 0])
    train = np.array([i for i in range(len(subjects)) if i not in set(val.tolist())])
    return train, val


class Clips(Dataset):
    def __init__(self, joints, scores, lengths, labels, train, space="2d"):
        self.joints = joints
        self.scores = scores
        self.lengths = lengths
        self.labels = labels
        self.train = train
        self.space = space

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        n = int(self.lengths[i])
        norm = sample_norm3d if self.space == "3d" else sample_norm
        x = norm(self.joints[i, :n], self.scores[i, :n], self.train)
        return torch.from_numpy(x), int(self.labels[i])
