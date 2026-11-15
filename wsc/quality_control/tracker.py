"""IoU tracker: links the detections of consecutive frames into tracks, so each object is counted once.

Per frame, detections are matched to the live tracks greedily by IoU (highest first, at least
`iou_match`; a track's box is its last matched box). Unmatched detections start new tracks; a track
unmatched for more than `max_age` frames ends. A track counts as an object once it was matched in
at least `min_hits` frames (one-frame flickers are not objects). Its class is the class with the
largest summed score over its detections (a vote, so one wrong frame does not relabel the object).

Box-only and greedy on purpose: on a belt the objects move a few pixels per frame in one
direction, so overlap between consecutive frames is high and appearance features are not needed.

With `motion=True` a track also keeps the box's change per frame (from its last two matches) and is
matched by its box moved forward to the current frame, so a track that missed frames is still found
where the belt has carried the object (candidate (a), stage "qc").
"""
from __future__ import annotations

import numpy as np


def _iou(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)  # noqa: E731
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


class IoUTracker:
    def __init__(self, n_classes, iou_match=0.3, max_age=2, min_hits=2, motion=False):
        self.n_classes, self.iou_match, self.max_age, self.min_hits = n_classes, iou_match, max_age, min_hits
        self.motion = motion
        self.tracks = []            # live tracks
        self.finished = []
        self.next_id = 1
        self.frame = -1

    def update(self, boxes, scores, classes):
        """Feed one frame's detections. Returns the track id of every detection (in input order)."""
        self.frame += 1
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        ids = np.zeros(len(boxes), dtype=np.int64)
        live = [t for t in self.tracks]
        if live and len(boxes):
            if self.motion:
                expected = np.array([t["box"] + t["velocity"] * (self.frame - t["last"]) for t in live])
            else:
                expected = np.array([t["box"] for t in live])
            iou = _iou(expected, boxes)
            pairs = sorted(((iou[i, j], i, j) for i in range(len(live)) for j in range(len(boxes))
                            if iou[i, j] >= self.iou_match), reverse=True)
            used_t, used_d = set(), set()
            for _, i, j in pairs:
                if i in used_t or j in used_d:
                    continue
                used_t.add(i)
                used_d.add(j)
                t = live[i]
                t["velocity"] = (boxes[j] - t["box"]) / max(1, self.frame - t["last"])
                t["box"], t["last"], t["hits"] = boxes[j], self.frame, t["hits"] + 1
                t["votes"][int(classes[j])] += float(scores[j])
                ids[j] = t["id"]
        for j in np.flatnonzero(ids == 0):
            votes = np.zeros(self.n_classes)
            votes[int(classes[j])] = float(scores[j])
            t = {"id": self.next_id, "box": boxes[j], "first": self.frame, "last": self.frame, "hits": 1, "votes": votes,
                 "velocity": np.zeros(4)}
            self.next_id += 1
            self.tracks.append(t)
            ids[j] = t["id"]
        still = []
        for t in self.tracks:
            (still if self.frame - t["last"] <= self.max_age else self.finished).append(t)
        self.tracks = still
        return ids

    def confirmed(self, include_live=True):
        """Tracks that count as objects, with their voted class."""
        pool = self.finished + (self.tracks if include_live else [])
        return [{"id": t["id"], "class": int(np.argmax(t["votes"])), "first": t["first"], "last": t["last"],
                 "hits": t["hits"]} for t in pool if t["hits"] >= self.min_hits]

    def counts(self):
        out = np.zeros(self.n_classes, dtype=np.int64)
        for t in self.confirmed():
            out[t["class"]] += 1
        return out
