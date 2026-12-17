"""Anomaly metrics."""
import numpy as np
from sklearn import metrics


def compute_imagewise_retrieval_metrics(
    anomaly_prediction_weights, anomaly_ground_truth_labels
):
    """
    Computes retrieval statistics (AUROC, FPR, TPR).

    Args:
        anomaly_prediction_weights: [np.array or list] [N] Assignment weights
                                    per image. Higher indicates higher
                                    probability of being an anomaly.
        anomaly_ground_truth_labels: [np.array or list] [N] Binary labels - 1
                                    if image is an anomaly, 0 if not.
    """
    fpr, tpr, thresholds = metrics.roc_curve(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    auroc = metrics.roc_auc_score(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    return {"auroc": auroc, "fpr": fpr, "tpr": tpr, "threshold": thresholds}


def compute_pixelwise_retrieval_metrics(anomaly_segmentations, ground_truth_masks):
    """
    Computes pixel-wise statistics (AUROC, FPR, TPR) for anomaly segmentations
    and ground truth segmentation masks.

    Args:
        anomaly_segmentations: [list of np.arrays or np.array] [NxHxW] Contains
                                generated segmentation masks.
        ground_truth_masks: [list of np.arrays or np.array] [NxHxW] Contains
                            predefined ground truth segmentation masks
    """
    if isinstance(anomaly_segmentations, list):
        anomaly_segmentations = np.stack(anomaly_segmentations)
    if isinstance(ground_truth_masks, list):
        ground_truth_masks = np.stack(ground_truth_masks)

    flat_anomaly_segmentations = anomaly_segmentations.ravel()
    flat_ground_truth_masks = ground_truth_masks.ravel()

    fpr, tpr, thresholds = metrics.roc_curve(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )
    auroc = metrics.roc_auc_score(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )

    precision, recall, thresholds = metrics.precision_recall_curve(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )
    F1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    optimal_threshold = thresholds[np.argmax(F1_scores)]
    predictions = (flat_anomaly_segmentations >= optimal_threshold).astype(int)
    fpr_optim = np.mean(predictions > flat_ground_truth_masks)
    fnr_optim = np.mean(predictions < flat_ground_truth_masks)

    return {
        "auroc": auroc,
        "fpr": fpr,
        "tpr": tpr,
        "optimal_threshold": optimal_threshold,
        "optimal_fpr": fpr_optim,
        "optimal_fnr": fnr_optim,
    }


# C4_OFFICIAL_SUBSPACEAD_AUPRO
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as cc_label

def compute_pro_auc_official(
    anomaly_maps,
    gt_masks,
    fpr_limit: float = 0.3,
    num_thresholds: int = 300,
    connectivity: int = 8,
):
    """Official SubspaceAD AUPRO rule, adapted only in function name."""
    preds = np.stack([
        np.asarray(prediction, dtype=np.float32)
        for prediction in anomaly_maps
    ])
    gts = np.stack([
        np.asarray(mask, dtype=np.uint8)
        for mask in gt_masks
    ])

    if preds.ndim == 4 and preds.shape[1] == 1:
        preds = preds[:, 0]

    if gts.ndim == 4 and gts.shape[1] == 1:
        gts = gts[:, 0]

    assert preds.shape == gts.shape, (
        f"shape mismatch: {preds.shape} vs {gts.shape}"
    )

    if not np.isfinite(preds).all():
        return float("nan")

    structure = generate_binary_structure(
        2, 2 if connectivity == 8 else 1
    )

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
        0.0, fpr_limit, num_thresholds + 1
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

    realized_fprs = false_positive_counts.astype(
        np.float64
    ) / negative_count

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

    if fprs_sorted[-1] > fpr_limit:
        cut = np.searchsorted(
            fprs_sorted,
            fpr_limit,
            side="right",
        )

        f0, f1 = fprs_sorted[cut - 1], fprs_sorted[cut]
        p0, p1 = pros_sorted[cut - 1], pros_sorted[cut]

        value_at_limit = (
            p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0)
            if f1 > f0 else p0
        )

        fprs_sorted = np.concatenate([
            fprs_sorted[:cut],
            [fpr_limit],
        ])

        pros_sorted = np.concatenate([
            pros_sorted[:cut],
            [value_at_limit],
        ])

    elif fprs_sorted[-1] < fpr_limit:
        fprs_sorted = np.concatenate([
            fprs_sorted,
            [fpr_limit],
        ])

        pros_sorted = np.concatenate([
            pros_sorted,
            [pros_sorted[-1]],
        ])

    return float(np.trapezoid(pros_sorted, fprs_sorted) / fpr_limit)


# C4_TABLE1_IMAGE_AUPR
def compute_imagewise_aupr(anomaly_scores, anomaly_labels):
    """Image-level AUPR / Average Precision."""
    return metrics.average_precision_score(
        np.asarray(anomaly_labels).astype(int),
        np.asarray(anomaly_scores, dtype=np.float64),
    )
