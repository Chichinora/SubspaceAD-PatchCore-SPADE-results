import numpy as np
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as cc_label
from sklearn.metrics import average_precision_score


def compute_image_aupr(labels, scores):
    """Image-level AUPR / Average Precision."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    return float(average_precision_score(labels, scores))


def compute_pro_auc(
    masks,
    anomaly_maps,
    max_fpr: float = 0.30,
    num_thresholds: int = 300,
):
    """
    Official SubspaceAD compute_aupro rule.
    Argument order keeps compatibility with the existing SPADE script:
    masks first, anomaly_maps second.
    """
    preds = np.stack([
        np.asarray(prediction, dtype=np.float32)
        for prediction in anomaly_maps
    ])

    gts = np.stack([
        np.asarray(mask, dtype=np.uint8)
        for mask in masks
    ])

    assert preds.shape == gts.shape, (
        f"shape mismatch: {preds.shape} vs {gts.shape}"
    )

    if not np.isfinite(preds).all():
        return float("nan")

    structure = generate_binary_structure(2, 2)  # 8-connectivity
    region_sorted_scores = []

    for image_index in range(gts.shape[0]):
        if gts[image_index].sum() == 0:
            continue

        labeled, region_count = cc_label(
            gts[image_index],
            structure=structure,
        )

        for region_id in range(1, region_count + 1):
            region_mask = labeled == region_id
            region_scores = preds[image_index][region_mask]
            region_sorted_scores.append(np.sort(region_scores))

    if not region_sorted_scores:
        return float("nan")

    negative_scores = preds[gts == 0]

    if negative_scores.size == 0:
        return float("nan")

    negative_scores = np.sort(negative_scores)
    negative_count = negative_scores.size

    target_fprs = np.linspace(
        0.0,
        max_fpr,
        num_thresholds + 1,
    )[1:]

    quantile_indices = np.clip(
        np.floor(
            (1.0 - target_fprs) * (negative_count - 1)
        ).astype(np.int64),
        0,
        negative_count - 1,
    )

    thresholds = negative_scores[quantile_indices]

    false_positive_counts = (
        negative_count
        - np.searchsorted(
            negative_scores,
            thresholds,
            side="left",
        )
    )

    realized_fprs = (
        false_positive_counts.astype(np.float64) / negative_count
    )

    pros_sum = np.zeros(num_thresholds, dtype=np.float64)

    for region_scores in region_sorted_scores:
        overlap_counts = (
            region_scores.size
            - np.searchsorted(
                region_scores,
                thresholds,
                side="left",
            )
        )
        pros_sum += overlap_counts / region_scores.size

    pros = pros_sum / len(region_sorted_scores)

    order = np.argsort(realized_fprs, kind="stable")
    fprs_sorted = np.concatenate([[0.0], realized_fprs[order]])
    pros_sorted = np.concatenate([[0.0], pros[order]])

    if fprs_sorted[-1] > max_fpr:
        cut = np.searchsorted(
            fprs_sorted,
            max_fpr,
            side="right",
        )

        f0, f1 = fprs_sorted[cut - 1], fprs_sorted[cut]
        p0, p1 = pros_sorted[cut - 1], pros_sorted[cut]

        value_at_limit = (
            p0 + (p1 - p0) * (max_fpr - f0) / (f1 - f0)
            if f1 > f0 else p0
        )

        fprs_sorted = np.concatenate([
            fprs_sorted[:cut],
            [max_fpr],
        ])

        pros_sorted = np.concatenate([
            pros_sorted[:cut],
            [value_at_limit],
        ])

    elif fprs_sorted[-1] < max_fpr:
        fprs_sorted = np.concatenate([
            fprs_sorted,
            [max_fpr],
        ])

        pros_sorted = np.concatenate([
            pros_sorted,
            [pros_sorted[-1]],
        ])

    return float(
        np.trapezoid(pros_sorted, fprs_sorted) / max_fpr
    )
