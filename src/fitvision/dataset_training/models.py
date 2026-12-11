"""Compact temporal exercise models with exportable CPU inference."""

import numpy as np
import torch
from torch import nn

from fitvision.recognition.sequence import FEATURE_COUNT


class TemporalGRU(nn.Module):
    def __init__(self, inputs, width, classes):
        super().__init__()
        self.temporal = nn.GRU(inputs, width, batch_first=True)
        self.head = nn.Linear(width, classes)

    def forward(self, data):
        return self.head(self.temporal(data)[1][-1])


class TemporalCNN(nn.Module):
    def __init__(self, inputs, width, classes, dense=False):
        super().__init__()
        self.dense = dense
        self.first = nn.Conv1d(inputs, width, 5)
        self.second = nn.Conv1d(width, width, 5, dilation=2)
        self.items = nn.Conv1d(width, classes, 1)

    def forward(self, data):
        value = data.transpose(1, 2)
        left = torch.nn.functional.pad
        value = self.first(left(value, (4, 0))).relu()
        value = self.second(left(value, (8, 0))).relu()
        scores = self.items(value).transpose(1, 2)
        return scores if self.dense else scores[:, -1]


class TemporalTransformer(nn.Module):
    def __init__(self, inputs, width, classes, steps=20):
        super().__init__()
        self.projection = nn.Linear(inputs, width)
        self.position = nn.Parameter(torch.zeros(1, steps, width))
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width*2), nn.GELU(), nn.Linear(width*2, width))
        self.head = nn.Linear(width, classes)
        self.scale = width ** -.5

    def forward(self, data):
        # Window end is the inference timestamp. Each key is at or before that endpoint.
        value = self.projection(data) + self.position
        attention = (self.query(value[:, -1:, :]) @ self.key(value).transpose(1, 2) * self.scale).softmax(dim=-1)
        pooled = self.norm(value[:, -1] + (attention @ self.value(value)).squeeze(1))
        return self.head(pooled + self.mlp(pooled))


def skeleton_graph():
    # V1 point order is shoulders, elbows, wrists, hips, knees, ankles, each left/right.
    pairs = ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (0, 6), (1, 7),
             (6, 7), (6, 8), (7, 9), (8, 10), (9, 11))
    adjacent = np.eye(12, dtype=np.float32)
    for a, b in pairs:
        adjacent[a, b] = adjacent[b, a] = 1.
    return adjacent


class SkeletonTemporalGraph(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.register_buffer("adjacency", torch.from_numpy(skeleton_graph()))
        self.node = nn.Linear(4, width)
        self.mix = nn.Linear(width, width)
        self.temporal = nn.Conv1d(width, width, 5)
        self.head = nn.Linear(width, classes)

    def forward(self, data):
        n, t, _ = data.shape
        xy = data[..., 20:44].reshape(n, t, 12, 2)
        mask = data[..., FEATURE_COUNT+20:FEATURE_COUNT+44].reshape(n, t, 12, 2)
        valid = mask.min(dim=-1, keepdim=True).values
        encoded = self.node(torch.cat((xy, mask), dim=-1)).relu() * valid
        neighbors = torch.matmul(self.adjacency, encoded) / torch.clamp(
            torch.matmul(self.adjacency, valid), min=1.)
        graph = (encoded + self.mix(neighbors).relu()) * valid
        pooled = graph.sum(dim=-2) / valid.sum(dim=-2).clamp(min=1.)
        time = self.temporal(torch.nn.functional.pad(pooled.transpose(1, 2), (4, 0))).relu()
        return self.head(time[:, :, -1])


def network(name, inputs, width, classes, steps=20):
    if name == "gru":
        return TemporalGRU(inputs, width, classes)
    if name == "tcn":
        return TemporalCNN(inputs, width, classes)
    if name == "transformer":
        return TemporalTransformer(inputs, width, classes, steps)
    if name == "skeleton-graph" and inputs == FEATURE_COUNT*2:
        return SkeletonTemporalGraph(width, classes)
    raise ValueError(f"Unsupported network and feature layout: {name}, {inputs}")
