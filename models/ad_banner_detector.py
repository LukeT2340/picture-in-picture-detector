import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class FeatureExtractor(nn.Module):
    """Feature extractor using ResNet50 backbone"""
    
    def __init__(self, pretrained=True):
        super(FeatureExtractor, self).__init__()
        if pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V2
            resnet = models.resnet50(weights=weights)
        else:
            resnet = models.resnet50(weights=None)
        
        # Remove the final classification layers
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        
        # Add adaptive pooling to handle different input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        return x


class SimilarityNet(nn.Module):
    """Network to compute similarity between template and frame features"""
    
    def __init__(self, feature_dim=2048):
        super(SimilarityNet, self).__init__()
        
        self.feature_dim = feature_dim
        
        # Feature processing layers
        self.template_proj = nn.Sequential(
            nn.Linear(feature_dim * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256)
        )
        
        self.frame_proj = nn.Sequential(
            nn.Linear(feature_dim * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256)
        )
        
        # Cross-attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)  # Binary classification (banner present or not)
        )
        
    def forward(self, template_features, frame_features):
        batch_size = template_features.size(0)
        
        # Flatten spatial dimensions
        template_flat = template_features.view(batch_size, -1)
        frame_flat = frame_features.view(batch_size, -1)
        
        # Project features
        template_proj = self.template_proj(template_flat)  # [B, 256]
        frame_proj = self.frame_proj(frame_flat)  # [B, 256]
        
        # Add sequence dimension for attention
        template_seq = template_proj.unsqueeze(1)  # [B, 1, 256]
        frame_seq = frame_proj.unsqueeze(1)  # [B, 1, 256]
        
        # Cross-attention
        attn_out, _ = self.attention(template_seq, frame_seq, frame_seq)
        attn_out = attn_out.squeeze(1)  # [B, 256]
        
        # Concatenate features
        combined = torch.cat([template_proj, attn_out], dim=1)  # [B, 512]
        
        # Classification
        similarity_score = self.classifier(combined)  # [B, 1]
        
        return similarity_score


class BoundingBoxRegressor(nn.Module):
    """Network to predict bounding box coordinates"""
    
    def __init__(self, feature_dim=2048):
        super(BoundingBoxRegressor, self).__init__()
        
        self.feature_dim = feature_dim
        
        # Feature fusion network
        self.fusion_net = nn.Sequential(
            nn.Linear(feature_dim * 7 * 7 * 2, 1024),  # Template + Frame features
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # [x, y, width, height] normalized coordinates
        )
        
    def forward(self, template_features, frame_features):
        batch_size = template_features.size(0)
        
        # Flatten and concatenate features
        template_flat = template_features.view(batch_size, -1)
        frame_flat = frame_features.view(batch_size, -1)
        combined = torch.cat([template_flat, frame_flat], dim=1)
        
        # Predict bounding box
        bbox = self.fusion_net(combined)
        
        # Apply sigmoid to normalize coordinates to [0, 1]
        bbox = torch.sigmoid(bbox)
        
        return bbox


class AdBannerDetector(nn.Module):
    """Complete ad banner detection model"""
    
    def __init__(self, pretrained=True):
        super(AdBannerDetector, self).__init__()
        
        # Shared feature extractor
        self.feature_extractor = FeatureExtractor(pretrained=pretrained)
        
        # Task-specific heads
        self.similarity_net = SimilarityNet()
        self.bbox_regressor = BoundingBoxRegressor()
        
    def forward(self, template_image, frame_image):
        """
        Args:
            template_image: Tensor of shape [B, 3, H, W] - ad banner template
            frame_image: Tensor of shape [B, 3, H, W] - video frame
            
        Returns:
            similarity_score: Tensor of shape [B, 1] - detection confidence
            bbox: Tensor of shape [B, 4] - normalized bounding box [x, y, w, h]
        """
        # Extract features
        template_features = self.feature_extractor(template_image)
        frame_features = self.feature_extractor(frame_image)
        
        # Compute similarity/detection score
        similarity_score = self.similarity_net(template_features, frame_features)
        
        # Predict bounding box
        bbox = self.bbox_regressor(template_features, frame_features)
        
        return similarity_score, bbox
    
    def detect(self, template_image, frame_image, threshold=0.5):
        """
        Inference method that returns detection results
        
        Args:
            template_image: Tensor of shape [B, 3, H, W] or single image
            frame_image: Tensor of shape [B, 3, H, W] or single image
            threshold: Detection confidence threshold
            
        Returns:
            detections: List of dictionaries with 'score', 'bbox', 'detected' keys
        """
        self.eval()
        
        with torch.no_grad():
            # Ensure batch dimension
            if template_image.dim() == 3:
                template_image = template_image.unsqueeze(0)
            if frame_image.dim() == 3:
                frame_image = frame_image.unsqueeze(0)
            
            # Forward pass
            scores, bboxes = self.forward(template_image, frame_image)
            
            # Apply sigmoid to scores and threshold
            scores = torch.sigmoid(scores)
            
            detections = []
            for i in range(scores.size(0)):
                score = scores[i].item()
                bbox = bboxes[i].cpu().numpy()
                detected = score > threshold
                
                detections.append({
                    'score': score,
                    'bbox': bbox,  # [x, y, width, height] in normalized coordinates
                    'detected': detected
                })
            
            return detections


def create_model(pretrained=True):
    """Factory function to create the model"""
    return AdBannerDetector(pretrained=pretrained)


if __name__ == "__main__":
    # Test the model
    model = create_model()
    
    # Create dummy inputs
    template = torch.randn(2, 3, 224, 224)
    frame = torch.randn(2, 3, 224, 224)
    
    # Forward pass
    scores, bboxes = model(template, frame)
    
    print(f"Similarity scores shape: {scores.shape}")
    print(f"Bounding boxes shape: {bboxes.shape}")
    
    # Test inference
    detections = model.detect(template, frame)
    print(f"Number of detections: {len(detections)}")
    print(f"First detection: {detections[0]}")