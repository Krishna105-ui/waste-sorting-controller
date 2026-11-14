#!/usr/bin/env python3
"""Assemble one SortWaste test scene (960x540 frames of the stage "prepare") into a 5-fps MP4 video.

The test scene was never used for training or for any choice; the video is the input of the
application's demo mode. Writes demo/sortwaste_test_scene.mp4 and a JSON with the scene's
annotated object count (from the track ids), which the demo compares with its own count.

    python tools/make_demo_video.py [--scene 0008-1805]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_json, write_json  # noqa: E402

PROCESSED = REPO / "data" / "processed" / "sortwaste"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=None, help="test scene id (default: the first one)")
    args = ap.parse_args(argv)
    coco = read_json(PROCESSED / "test.json")
    scenes = sorted({im["scene"] for im in coco["images"]})
    scene = args.scene or scenes[0]
    images = sorted((im for im in coco["images"] if im["scene"] == scene), key=lambda im: im["frame"])
    if not images:
        raise SystemExit(f"scene {scene} not found; test scenes: {scenes}")
    out = REPO / "demo"
    out.mkdir(exist_ok=True)
    first = cv2.imread(str(PROCESSED / "images" / "test" / images[0]["file_name"]))
    writer = cv2.VideoWriter(str(out / "sortwaste_test_scene.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5.0,
                             (first.shape[1], first.shape[0]))
    for im in images:
        writer.write(cv2.imread(str(PROCESSED / "images" / "test" / im["file_name"])))
    writer.release()
    ids = {im["id"] for im in images}
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    tracks = {}
    for a in coco["annotations"]:
        if a["image_id"] in ids:
            tracks[a["track_id"]] = a["category_id"]
    per_class = {n: sum(1 for c in tracks.values() if c == i) for i, n in enumerate(names)}
    write_json(out / "sortwaste_test_scene.json", {"scene": scene, "frames": len(images), "fps": 5.0,
                                                   "objects": len(tracks), "objects_per_class": per_class,
                                                   "source": "SortWaste test split, prepared 960x540 frames"})
    print(f"[demo] scene {scene}: {len(images)} frames, {len(tracks)} annotated objects -> {out / 'sortwaste_test_scene.mp4'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
