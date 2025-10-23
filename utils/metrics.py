import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from typing import Dict, Tuple


def compute_bbox_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of bounding boxes.
    
    Args:
        boxes1: Array of shape [N, 4] with format [x, y, width, height]
        boxes2: Array of shape [N, 4] with format [x, y, width, height]
    
    Returns:
        Array of IoU values for each pair
    """
    # Convert to [x1, y1, x2, y2] format
    boxes1_x1y1x2y2 = xywh_to_x1y1x2y2(boxes1)
    boxes2_x1y1x2y2 = xywh_to_x1y1x2y2(boxes2)
    
    # Compute intersection
    x1 = np.maximum(boxes1_x1y1x2y2[:, 0], boxes2_x1y1x2y2[:, 0])
    y1 = np.maximum(boxes1_x1y1x2y2[:, 1], boxes2_x1y1x2y2[:, 1])
    x2 = np.minimum(boxes1_x1y1x2y2[:, 2], boxes2_x1y1x2y2[:, 2])
    y2 = np.minimum(boxes1_x1y1x2y2[:, 3], boxes2_x1y1x2y2[:, 3])
    
    # Compute intersection area
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    
    # Compute areas
    area1 = boxes1[:, 2] * boxes1[:, 3]  # width * height
    area2 = boxes2[:, 2] * boxes2[:, 3]  # width * height
    
    # Compute union
    union = area1 + area2 - intersection
    
    # Compute IoU
    iou = intersection / (union + 1e-8)
    
    return iou


def xywh_to_x1y1x2y2(boxes: np.ndarray) -> np.ndarray:
    """Convert [x, y, w, h] to [x1, y1, x2, y2] format"""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    return np.stack([x1, y1, x2, y2], axis=1)


def compute_detection_metrics(pred_scores: np.ndarray, 
                            gt_labels: np.ndarray,
                            threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute detection metrics (accuracy, precision, recall, F1).
    
    Args:
        pred_scores: Predicted scores [N]
        gt_labels: Ground truth labels [N] (0 or 1)
        threshold: Classification threshold
    
    Returns:
        Dictionary with metric values
    """
    # Convert scores to binary predictions
    pred_labels = (pred_scores > threshold).astype(int)
    gt_labels = gt_labels.astype(int)
    
    # Compute metrics
    accuracy = accuracy_score(gt_labels, pred_labels)
    
    # Handle case where there are no positive samples
    if gt_labels.sum() == 0:
        precision = 0.0 if pred_labels.sum() > 0 else 1.0
        recall = 1.0  # No positive samples to miss
        f1 = 0.0
    elif pred_labels.sum() == 0:
        precision = 1.0  # No false positives
        recall = 0.0    # All positive samples missed
        f1 = 0.0
    else:
        precision = precision_score(gt_labels, pred_labels, zero_division=0)
        recall = recall_score(gt_labels, pred_labels, zero_division=0)
        f1 = f1_score(gt_labels, pred_labels, zero_division=0)
    
    # Compute AUC if possible
    try:
        auc = roc_auc_score(gt_labels, pred_scores)
    except ValueError:
        # Only one class present
        auc = 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc': auc
    }


def compute_bbox_metrics(pred_boxes: np.ndarray,
                        gt_boxes: np.ndarray,
                        gt_labels: np.ndarray,
                        iou_thresholds: list = None) -> Dict[str, float]:
    """
    Compute bounding box metrics.
    
    Args:
        pred_boxes: Predicted bounding boxes [N, 4]
        gt_boxes: Ground truth bounding boxes [N, 4]
        gt_labels: Ground truth labels [N] (0 or 1)
        iou_thresholds: List of IoU thresholds for evaluation
    
    Returns:
        Dictionary with bbox metrics
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.7, 0.9]
    
    # Filter positive samples
    positive_mask = gt_labels == 1
    
    if positive_mask.sum() == 0:
        # No positive samples
        return {
            'mean_iou': 0.0,
            **{f'accuracy_iou_{th:.1f}': 1.0 for th in iou_thresholds}
        }
    
    pred_pos = pred_boxes[positive_mask]
    gt_pos = gt_boxes[positive_mask]
    
    # Compute IoU for positive samples
    ious = compute_bbox_iou(pred_pos, gt_pos)
    
    metrics = {
        'mean_iou': np.mean(ious)
    }
    
    # Compute accuracy at different IoU thresholds
    for threshold in iou_thresholds:
        accurate_boxes = (ious > threshold).sum()
        total_boxes = len(ious)
        accuracy = accurate_boxes / total_boxes if total_boxes > 0 else 0.0
        metrics[f'accuracy_iou_{threshold:.1f}'] = accuracy
    
    return metrics


def compute_metrics(pred_scores: np.ndarray,
                   pred_boxes: np.ndarray,
                   gt_labels: np.ndarray,
                   gt_boxes: np.ndarray,
                   score_threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute comprehensive metrics for ad banner detection.
    
    Args:
        pred_scores: Predicted detection scores [N]
        pred_boxes: Predicted bounding boxes [N, 4]
        gt_labels: Ground truth labels [N]
        gt_boxes: Ground truth bounding boxes [N, 4]
        score_threshold: Score threshold for classification
    
    Returns:
        Dictionary with all metrics
    """
    # Flatten arrays if needed
    pred_scores = pred_scores.flatten()
    gt_labels = gt_labels.flatten()
    
    # Compute detection metrics
    detection_metrics = compute_detection_metrics(pred_scores, gt_labels, score_threshold)
    
    # Compute bounding box metrics
    bbox_metrics = compute_bbox_metrics(pred_boxes, gt_boxes, gt_labels)
    
    # Combine all metrics
    all_metrics = {
        **detection_metrics,
        **bbox_metrics
    }
    
    return all_metrics


def evaluate_at_multiple_thresholds(pred_scores: np.ndarray,
                                  pred_boxes: np.ndarray,
                                  gt_labels: np.ndarray,
                                  gt_boxes: np.ndarray,
                                  score_thresholds: list = None) -> Dict[str, list]:
    """
    Evaluate metrics at multiple score thresholds.
    
    Args:
        pred_scores: Predicted detection scores [N]
        pred_boxes: Predicted bounding boxes [N, 4]
        gt_labels: Ground truth labels [N]
        gt_boxes: Ground truth bounding boxes [N, 4]
        score_thresholds: List of score thresholds to evaluate
    
    Returns:
        Dictionary with lists of metric values at each threshold
    """
    if score_thresholds is None:
        score_thresholds = np.arange(0.1, 1.0, 0.1)
    
    results = {
        'thresholds': score_thresholds,
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1_score': [],
        'mean_iou': []
    }
    
    for threshold in score_thresholds:
        metrics = compute_metrics(pred_scores, pred_boxes, gt_labels, gt_boxes, threshold)
        
        results['accuracy'].append(metrics['accuracy'])
        results['precision'].append(metrics['precision'])
        results['recall'].append(metrics['recall'])
        results['f1_score'].append(metrics['f1_score'])
        results['mean_iou'].append(metrics['mean_iou'])
    
    return results


def find_best_threshold(pred_scores: np.ndarray,
                       pred_boxes: np.ndarray,
                       gt_labels: np.ndarray,
                       gt_boxes: np.ndarray,
                       metric: str = 'f1_score') -> Tuple[float, float]:
    """
    Find the best score threshold based on a specific metric.
    
    Args:
        pred_scores: Predicted detection scores [N]
        pred_boxes: Predicted bounding boxes [N, 4]
        gt_labels: Ground truth labels [N]
        gt_boxes: Ground truth bounding boxes [N, 4]
        metric: Metric to optimize ('f1_score', 'accuracy', etc.)
    
    Returns:
        Tuple of (best_threshold, best_metric_value)
    """
    results = evaluate_at_multiple_thresholds(pred_scores, pred_boxes, gt_labels, gt_boxes)
    
    if metric not in results:
        raise ValueError(f"Metric '{metric}' not available. Choose from: {list(results.keys())}")
    
    metric_values = results[metric]
    best_idx = np.argmax(metric_values)
    best_threshold = results['thresholds'][best_idx]
    best_value = metric_values[best_idx]
    
    return best_threshold, best_value


def print_metrics(metrics: Dict[str, float], title: str = "Metrics"):
    """Pretty print metrics"""
    print(f"\n{title}")
    print("=" * len(title))
    
    # Detection metrics
    print("Detection Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"  AUC:       {metrics['auc']:.4f}")
    
    # Bounding box metrics
    print("\nBounding Box Metrics:")
    print(f"  Mean IoU:  {metrics['mean_iou']:.4f}")
    
    # IoU accuracy at different thresholds
    for key, value in metrics.items():
        if key.startswith('accuracy_iou_'):
            threshold = key.split('_')[-1]
            print(f"  Acc@IoU{threshold}: {value:.4f}")


if __name__ == "__main__":
    # Test the metrics
    print("Testing metrics...")
    
    # Create dummy data
    n_samples = 100
    pred_scores = np.random.random(n_samples)
    pred_boxes = np.random.random((n_samples, 4))
    gt_labels = np.random.randint(0, 2, n_samples)
    gt_boxes = np.random.random((n_samples, 4))
    
    # Compute metrics
    metrics = compute_metrics(pred_scores, pred_boxes, gt_labels, gt_boxes)
    print_metrics(metrics, "Test Metrics")
    
    # Find best threshold
    best_threshold, best_f1 = find_best_threshold(pred_scores, pred_boxes, gt_labels, gt_boxes)
    print(f"\nBest threshold: {best_threshold:.2f} (F1: {best_f1:.4f})")
    
    print("\nMetrics test completed!")