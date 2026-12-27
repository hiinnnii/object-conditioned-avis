"""Micro precision and recall for class-aware, one-to-one frame mask matching."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment


def by_video(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["video_id"]].append(row)
    return grouped


def frame_masks(tracks, index, height, width):
    regions, classes = [], []
    for track in tracks:
        region = track["segmentations"][index]
        if not region:
            continue
        if isinstance(region, list):
            region = mask.merge(mask.frPyObjects(region, height, width))
        elif isinstance(region["counts"], list):
            region = mask.frPyObjects(region, height, width)
        if mask.area(region) > 0:
            regions.append(region)
            classes.append(track["category_id"])
    return regions, np.asarray(classes)


def evaluate(annotation, predictions, threshold):
    videos = annotation["videos"]
    if any(row.get("iscrowd", 0) for row in annotation["annotations"]):
        raise ValueError("Crowd annotations require an explicit ignore policy.")
    truth = by_video(annotation["annotations"])
    pred = by_video(predictions)
    if not pred.keys() <= {video["id"] for video in videos}:
        raise ValueError("Predictions refer to videos outside the annotation split.")
    tp = fp = fn = 0
    for video in videos:
        ground_truth = truth[video["id"]]
        candidates = pred[video["id"]]
        length = video["length"]
        if any(len(track["segmentations"]) != length for track in ground_truth + candidates):
            raise ValueError(f"Unexpected track length for video {video['id']}")
        for index in range(length):
            shape = video["height"], video["width"]
            targets, target_labels = frame_masks(ground_truth, index, *shape)
            proposals, proposal_labels = frame_masks(candidates, index, *shape)
            matched = 0
            if targets and proposals:
                overlap = mask.iou(proposals, targets, [0] * len(targets))
                valid = (overlap >= threshold) & (proposal_labels[:, None] == target_labels[None, :])
                # Maximize the number of valid matches first, and summed IoU second.
                utility = valid * (min(valid.shape) + 1) + np.where(valid, overlap, 0)
                rows, cols = linear_sum_assignment(-utility)
                matched = int(valid[rows, cols].sum())
            tp += matched
            fp += len(proposals) - matched
            fn += len(targets) - matched
    return dict(tp=tp, fp=fp, fn=fn, precision=100 * tp / (tp + fp) if tp + fp else None,
                recall=100 * tp / (tp + fn) if tp + fn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be in (0, 1]")
    print(json.dumps(evaluate(json.loads(args.annotation.read_text()),
                              json.loads(args.predictions.read_text()), args.iou), indent=2))


if __name__ == "__main__":
    main()
