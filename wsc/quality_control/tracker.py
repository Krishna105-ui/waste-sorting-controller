"""IoU tracker: links the detections of consecutive frames into tracks, so each object is counted once.

Per frame, detections are matched to the live tracks greedily by IoU (highest first, at least
`iou_match`; a track's box is its last matched box). Unmatched detections start new tracks; a track
unmatched for more than `max_age` frames ends. A track counts as an object once it was matched in
at least `min_hits` frames (one-frame flickers are not objects). Its class is the class with the
largest summed score over its detections (a vote, so one wrong frame does not relabel the object).

Box-only and greedy on purpose: appearance features are not needed when the expected position of
each object is known. `motion` says where a track is expected in the current frame:

  False   at its last box (the original tracker: assumes the objects barely move between frames)
  True    at its last box moved on by its own last change per frame (candidate (a), stage "qc",
          Q-01); a track needs one IoU link before it has a velocity
  "belt"  at its last box moved by the belt's shift since then (candidate (e), Q-02). The belt
          carries all objects together, so one shift per frame is estimated from the boxes of the
          previous frame and this one (`estimate_shift`). On SortWaste the belt moves an object about
          60 px per frame at 5 frames/s, more than half its size, so without it consecutive boxes of
          one object hardly overlap (Q-01).
"""
from __future__ import annotations

import numpy as np

MOTIONS = (False, True, "belt")
SHIFT_GATE = 0.5          # a previous box supports a shift if, moved by it, it overlaps a current box by this IoU
SHIFT_SUPPORT = 2         # boxes that must support a shift; with fewer, the frame keeps the last shift
SHIFT_MAX_BOXES = 40      # boxes per frame used for the estimate (the highest-scoring first), bounds the cost


def motion_text(motion):
    return {False: "off", True: "per track", "belt": "belt shift"}[motion]


def _iou(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)  # noqa: E731
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def estimate_shift(prev_boxes, boxes, prior=(0.0, 0.0), gate=SHIFT_GATE, min_support=SHIFT_SUPPORT,
                   max_boxes=SHIFT_MAX_BOXES):
    """One shift (dx, dy) that carries the boxes of the previous frame onto those of this frame.

    Every pair of a previous and a current box proposes its centre displacement (the prior is a proposal
    too). A proposal scores the summed IoU of the previous boxes moved by it with their best current box,
    counting overlaps of at least `gate`; ties go to the proposal closest to the prior. The best proposal
    is refined to the median displacement of the boxes it matched. Returns (shift, boxes matched); with
    fewer than `min_support` boxes matched, (prior, matched): the belt is assumed to keep its speed.
    """
    prev = np.asarray(prev_boxes, np.float64).reshape(-1, 4)[:max_boxes]
    cur = np.asarray(boxes, np.float64).reshape(-1, 4)[:max_boxes]
    prior = np.asarray(prior, np.float64).reshape(2)
    if len(prev) < min_support or len(cur) < min_support:
        return prior.copy(), 0
    cp, cc = (prev[:, :2] + prev[:, 2:]) / 2, (cur[:, :2] + cur[:, 2:]) / 2
    cand = np.concatenate([(cc[None] - cp[:, None]).reshape(-1, 2), prior[None]])        # (K, 2)
    moved = prev[None] + np.tile(cand, 2)[:, None, :]                                     # (K, P, 4)
    lt = np.maximum(moved[:, :, None, :2], cur[None, None, :, :2])
    rb = np.minimum(moved[:, :, None, 2:], cur[None, None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)                                           # (K, P, C)
    area_p = np.clip(prev[:, 2] - prev[:, 0], 0, None) * np.clip(prev[:, 3] - prev[:, 1], 0, None)
    area_c = np.clip(cur[:, 2] - cur[:, 0], 0, None) * np.clip(cur[:, 3] - cur[:, 1], 0, None)
    union = area_p[None, :, None] + area_c[None, None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    best = iou.max(-1)                                                                    # (K, P)
    good = best >= gate
    score = np.where(good, best, 0.0).sum(-1)
    top = np.flatnonzero(score >= score.max() - 1e-9)
    k = int(top[np.argmin(np.linalg.norm(cand[top] - prior, axis=1))])
    support = int(good[k].sum())
    if support < min_support:
        return prior.copy(), support
    j = iou[k].argmax(-1)
    return np.median(cc[j[good[k]]] - cp[good[k]], axis=0), support


class IoUTracker:
    def __init__(self, n_classes, iou_match=0.3, max_age=2, min_hits=2, motion=False):
        if motion not in MOTIONS or not isinstance(motion, (bool, str)):
            raise ValueError(f"motion must be one of {MOTIONS}, not {motion!r}")
        self.n_classes, self.iou_match, self.max_age, self.min_hits = n_classes, iou_match, max_age, min_hits
        self.motion = motion
        self.tracks = []            # live tracks
        self.finished = []
        self.next_id = 1
        self.frame = -1
        self.prev_boxes = np.zeros((0, 4))     # belt: the previous frame's boxes
        self.shift = np.zeros(2)               # belt: the last shift per frame
        self.offset = np.zeros(2)              # belt: the belt's movement since the first frame
        self.shifts = []                       # belt: (dx, dy, boxes supporting it) per frame

    def _expected(self, t):
        if self.motion == "belt":
            return t["box"] + np.tile(self.offset - t["offset"], 2)
        if self.motion:
            return t["box"] + t["velocity"] * (self.frame - t["last"])
        return t["box"]

    def update(self, boxes, scores, classes):
        """Feed one frame's detections. Returns the track id of every detection (in input order)."""
        self.frame += 1
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        if self.motion == "belt":
            self.shift, support = estimate_shift(self.prev_boxes, boxes, self.shift)
            self.offset = self.offset + self.shift
            self.prev_boxes = boxes
            self.shifts.append((float(self.shift[0]), float(self.shift[1]), support))
        ids = np.zeros(len(boxes), dtype=np.int64)
        live = [t for t in self.tracks]
        if live and len(boxes):
            iou = _iou(np.array([self._expected(t) for t in live]), boxes)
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
                t["box"], t["last"], t["hits"], t["offset"] = boxes[j], self.frame, t["hits"] + 1, self.offset.copy()
                t["votes"][int(classes[j])] += float(scores[j])
                ids[j] = t["id"]
        for j in np.flatnonzero(ids == 0):
            votes = np.zeros(self.n_classes)
            votes[int(classes[j])] = float(scores[j])
            t = {"id": self.next_id, "box": boxes[j], "first": self.frame, "last": self.frame, "hits": 1, "votes": votes,
                 "velocity": np.zeros(4), "offset": self.offset.copy()}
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
