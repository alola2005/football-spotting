import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from labels_snbas import parse_game


class SNBASClips(Dataset):
    """Returns (frames[T,3,H,W], event_labels[T], team_labels[T])."""

    def __init__(self, games, labels_root, frame_root, clip_len=100, stride=50):
        self.frame_root = frame_root
        self.clip_len = clip_len
        self.events = {}
        self.index = []
        for g in games:
            self.events[g] = parse_game(f"{labels_root}/{g}/Labels-ball.json")
            n = len([f for f in os.listdir(f"{frame_root}/{g}") if f.endswith(".jpg")])
            for s in range(0, n - clip_len + 1, stride):
                self.index.append((g, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        g, s = self.index[i]
        frames = []
        for f in range(s, s + self.clip_len):
            img = cv2.imread(f"{self.frame_root}/{g}/frame{f}.jpg")
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
        y = torch.zeros(self.clip_len, dtype=torch.long)       # 0 = background
        team = torch.full((self.clip_len,), -1, dtype=torch.long)
        for frame, cls, t in self.events[g]:
            if s <= frame < s + self.clip_len:
                y[frame - s] = cls
                team[frame - s] = t
        return x, y, team