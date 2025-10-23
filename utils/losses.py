import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """
    Combined loss function for ad banner detection.
    Combines binary classification loss for detection and regression loss for bounding boxes.
    """
    
    def __init__(self, detection_weight=1.0, bbox_weight=1.0, iou_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.detection_weight = detection_weight
        self.bbox_weight = bbox_weight
        self.iou_weight = iou_weight
        
        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction='none')
        
    def compute_iou_loss(self, pred_boxes, gt_boxes, labels):
        """
        Compute IoU loss for bounding boxes.
        Only computed for positive samples (where labels == 1).
        """
        # Filter positive samples
        positive_mask = (labels == 1).squeeze()
        
        if positive_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_boxes.device, requires_grad=True)
        
        pred_positive = pred_boxes[positive_mask]
        gt_positive = gt_boxes[positive_mask]
        
        # Compute IoU
        iou = self.compute_bbox_iou(pred_positive, gt_positive)
        
        # IoU loss (1 - IoU)
        iou_loss = 1.0 - iou.mean()
        
        return iou_loss
    
    def compute_bbox_iou(self, boxes1, boxes2):
        """
        Compute IoU between two sets of boxes.
        Boxes format: [x, y, width, height] (normalized coordinates)
        """
        # Convert to [x1, y1, x2, y2] format
        boxes1_x1y1x2y2 = self.xywh_to_x1y1x2y2(boxes1)
        boxes2_x1y1x2y2 = self.xywh_to_x1y1x2y2(boxes2)
        
        # Compute intersection
        x1 = torch.max(boxes1_x1y1x2y2[:, 0], boxes2_x1y1x2y2[:, 0])
        y1 = torch.max(boxes1_x1y1x2y2[:, 1], boxes2_x1y1x2y2[:, 1])
        x2 = torch.min(boxes1_x1y1x2y2[:, 2], boxes2_x1y1x2y2[:, 2])
        y2 = torch.min(boxes1_x1y1x2y2[:, 3], boxes2_x1y1x2y2[:, 3])
        
        # Compute intersection area
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        # Compute areas
        area1 = boxes1[:, 2] * boxes1[:, 3]  # width * height
        area2 = boxes2[:, 2] * boxes2[:, 3]  # width * height
        
        # Compute union
        union = area1 + area2 - intersection
        
        # Compute IoU
        iou = intersection / (union + 1e-8)  # Add small epsilon to avoid division by zero
        
        return iou
    
    def xywh_to_x1y1x2y2(self, boxes):
        """Convert [x, y, w, h] to [x1, y1, x2, y2] format"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        return torch.stack([x1, y1, x2, y2], dim=1)
    
    def forward(self, pred_scores, pred_boxes, gt_labels, gt_boxes):
        """
        Compute combined loss.
        
        Args:
            pred_scores: Predicted detection scores [B, 1]
            pred_boxes: Predicted bounding boxes [B, 4] (x, y, w, h)
            gt_labels: Ground truth labels [B] (0 or 1)
            gt_boxes: Ground truth bounding boxes [B, 4] (x, y, w, h)
        """
        # Classification loss (detection)
        detection_loss = self.bce_loss(pred_scores.squeeze(), gt_labels)
        
        # Bounding box regression loss (only for positive samples)
        positive_mask = (gt_labels == 1)
        
        if positive_mask.sum() > 0:
            # L1 loss for bounding boxes
            bbox_l1_loss = self.smooth_l1_loss(pred_boxes, gt_boxes)
            bbox_l1_loss = bbox_l1_loss[positive_mask].mean()
            
            # IoU loss
            iou_loss = self.compute_iou_loss(pred_boxes, gt_boxes, gt_labels.unsqueeze(1))
            
            # Combined bbox loss
            bbox_loss = bbox_l1_loss + self.iou_weight * iou_loss
        else:
            bbox_loss = torch.tensor(0.0, device=pred_scores.device, requires_grad=True)
        
        # Total loss
        total_loss = (self.detection_weight * detection_loss + 
                     self.bbox_weight * bbox_loss)
        
        return total_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in detection tasks.
    """
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predictions (logits) [B, 1]
            targets: Ground truth labels [B]
        """
        # Compute BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(inputs.squeeze(), targets, reduction='none')
        
        # Compute probabilities
        probs = torch.sigmoid(inputs.squeeze())
        
        # Compute focal weight
        # For positive samples: (1 - p)^gamma
        # For negative samples: p^gamma
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply alpha weighting
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        # Compute focal loss
        focal_loss = alpha_weight * focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class GIoULoss(nn.Module):
    """
    Generalized IoU Loss for bounding box regression.
    """
    
    def __init__(self):
        super(GIoULoss, self).__init__()
    
    def forward(self, pred_boxes, gt_boxes):
        """
        Args:
            pred_boxes: Predicted boxes [N, 4] (x, y, w, h)
            gt_boxes: Ground truth boxes [N, 4] (x, y, w, h)
        """
        # Convert to [x1, y1, x2, y2] format
        pred_x1y1x2y2 = self.xywh_to_x1y1x2y2(pred_boxes)
        gt_x1y1x2y2 = self.xywh_to_x1y1x2y2(gt_boxes)
        
        # Compute IoU
        iou = self.compute_iou(pred_x1y1x2y2, gt_x1y1x2y2)
        
        # Compute enclosing box
        enclosing_x1 = torch.min(pred_x1y1x2y2[:, 0], gt_x1y1x2y2[:, 0])
        enclosing_y1 = torch.min(pred_x1y1x2y2[:, 1], gt_x1y1x2y2[:, 1])
        enclosing_x2 = torch.max(pred_x1y1x2y2[:, 2], gt_x1y1x2y2[:, 2])
        enclosing_y2 = torch.max(pred_x1y1x2y2[:, 3], gt_x1y1x2y2[:, 3])
        
        enclosing_area = (enclosing_x2 - enclosing_x1) * (enclosing_y2 - enclosing_y1)
        
        # Compute union area
        pred_area = pred_boxes[:, 2] * pred_boxes[:, 3]
        gt_area = gt_boxes[:, 2] * gt_boxes[:, 3]
        
        # Intersection area
        intersection_x1 = torch.max(pred_x1y1x2y2[:, 0], gt_x1y1x2y2[:, 0])
        intersection_y1 = torch.max(pred_x1y1x2y2[:, 1], gt_x1y1x2y2[:, 1])
        intersection_x2 = torch.min(pred_x1y1x2y2[:, 2], gt_x1y1x2y2[:, 2])
        intersection_y2 = torch.min(pred_x1y1x2y2[:, 3], gt_x1y1x2y2[:, 3])
        
        intersection_area = torch.clamp(intersection_x2 - intersection_x1, min=0) * \
                           torch.clamp(intersection_y2 - intersection_y1, min=0)
        
        union_area = pred_area + gt_area - intersection_area
        
        # Compute GIoU
        giou = iou - (enclosing_area - union_area) / (enclosing_area + 1e-8)
        
        # GIoU loss
        giou_loss = 1 - giou.mean()
        
        return giou_loss
    
    def xywh_to_x1y1x2y2(self, boxes):
        """Convert [x, y, w, h] to [x1, y1, x2, y2] format"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        return torch.stack([x1, y1, x2, y2], dim=1)
    
    def compute_iou(self, boxes1, boxes2):
        """Compute IoU between boxes in x1y1x2y2 format"""
        # Intersection
        x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        y2 = torch.min(boxes1[:, 3], boxes2[:, 3])
        
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        # Areas
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        # Union
        union = area1 + area2 - intersection
        
        # IoU
        iou = intersection / (union + 1e-8)
        
        return iou


if __name__ == "__main__":
    # Test the loss functions
    print("Testing loss functions...")
    
    # Create dummy data
    batch_size = 4
    pred_scores = torch.randn(batch_size, 1)
    pred_boxes = torch.rand(batch_size, 4)  # Random boxes [0, 1]
    gt_labels = torch.randint(0, 2, (batch_size,)).float()
    gt_boxes = torch.rand(batch_size, 4)
    
    # Test CombinedLoss
    criterion = CombinedLoss()
    loss = criterion(pred_scores, pred_boxes, gt_labels, gt_boxes)
    print(f"Combined loss: {loss.item():.4f}")
    
    # Test FocalLoss
    focal_loss = FocalLoss()
    fl = focal_loss(pred_scores, gt_labels)
    print(f"Focal loss: {fl.item():.4f}")
    
    # Test GIoULoss (only positive samples)
    positive_mask = gt_labels == 1
    if positive_mask.sum() > 0:
        giou_loss = GIoULoss()
        gl = giou_loss(pred_boxes[positive_mask], gt_boxes[positive_mask])
        print(f"GIoU loss: {gl.item():.4f}")
    
    print("Loss functions test completed!")