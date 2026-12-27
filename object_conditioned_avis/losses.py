"""GT-supervised, same-class hard negatives from real single-source frames."""
import torch
from torch.nn import functional as F

def real_hard_negative_loss(delta, masks, candidate_labels, class_probability,
                            targets, gt_labels, matches, max_negatives=4):
    zero = delta.sum() * 0.
    classification, ranking, retention = [], [], []
    negative_count = 0
    eligible_frames = 0
    # Selection is prediction/GT based and detached from optimization.
    with torch.no_grad():
        regions = masks > 0
        area = regions.flatten(2).sum(-1)
        quality = (masks.sigmoid() * regions).flatten(2).sum(-1) / area.clamp_min(1)
        native_score = class_probability[:, None] * quality
        visible = targets.flatten(2).sum(-1) > 0
    qi, gi = matches
    for frame in range(masks.shape[1]):
        active = torch.nonzero(visible[:, frame]).flatten()
        # Empty and multiple-source frames keep the existing losses only.
        if len(active) != 1:
            continue
        gt_index = int(active[0])
        label = gt_labels[gt_index]
        positions = torch.nonzero(gi == gt_index).flatten()
        if not len(positions):
            continue
        positive = int(qi[positions[0]])
        with torch.no_grad():
            gt = targets[gt_index, frame] > .5
            intersection = (regions[:, frame] & gt).flatten(1).sum(-1)
            union = area[:, frame] + gt.sum() - intersection
            iou = intersection / union.clamp_min(1)
            # A reliable positive is required before teaching suppression.
            if candidate_labels[positive] != label or iou[positive] < .5:
                continue
            overlap_fraction = intersection / area[:, frame].clamp_min(1)
            eligible = ((candidate_labels == label) & (area[:, frame] >= 4)
                        & (overlap_fraction <= .05) & (native_score[:, frame] >= .3))
            eligible[positive] = False
            negatives = torch.nonzero(eligible).flatten()
            if not len(negatives):
                continue
            order = native_score[negatives, frame].argsort(descending=True)
            negatives = negatives[order[:max_negatives]]
        positive_delta = delta[positive, frame]
        negative_delta = delta[negatives, frame]
        classification.append(.5 * (F.softplus(-positive_delta)
                                     + F.softplus(negative_delta).mean()))
        ranking.append(F.softplus(1. + negative_delta - positive_delta).mean())
        # Preserve the native positive candidate's quality-weighted output score.
        adjusted = masks[positive, frame] + positive_delta
        foreground = adjusted > 0
        adjusted_quality = (adjusted.sigmoid() * foreground).sum() / foreground.sum().clamp_min(1)
        adjusted_score = class_probability[positive] * adjusted_quality
        retention.append(F.relu(native_score[positive, frame] - adjusted_score))
        negative_count += len(negatives)
        eligible_frames += 1
    mean = lambda terms: torch.stack(terms).mean() if terms else zero
    return dict(loss_real_activity=.1 * mean(classification),
                loss_real_ranking=.1 * mean(ranking),
                loss_real_retention=2. * mean(retention)), dict(
                    hard_negative_frames=eligible_frames,
                    hard_negative_candidates=negative_count)
