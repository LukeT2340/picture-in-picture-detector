#!/usr/bin/env python3
"""
Test script to verify the ad banner detection system works correctly.
"""

import os
import sys
import torch

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def test_model_import():
    """Test that the model can be imported"""
    print("Testing model import...")
    try:
        from models.ad_banner_detector import create_model
        print("✓ Model import successful")
        return True
    except ImportError as e:
        print(f"✗ Model import failed: {e}")
        return False

def test_model_creation():
    """Test model creation"""
    print("Testing model creation...")
    try:
        from models.ad_banner_detector import create_model
        model = create_model(pretrained=False)
        print(f"✓ Model created successfully")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def test_model_forward():
    """Test model forward pass"""
    print("Testing model forward pass...")
    try:
        from models.ad_banner_detector import create_model
        model = create_model(pretrained=False)
        model.eval()
        
        # Create dummy inputs
        template = torch.randn(2, 3, 224, 224)
        frame = torch.randn(2, 3, 224, 224)
        
        with torch.no_grad():
            scores, bboxes = model(template, frame)
        
        print(f"✓ Forward pass successful")
        print(f"  Score shape: {scores.shape}")
        print(f"  Bbox shape: {bboxes.shape}")
        print(f"  Score range: [{scores.min().item():.3f}, {scores.max().item():.3f}]")
        print(f"  Bbox range: [{bboxes.min().item():.3f}, {bboxes.max().item():.3f}]")
        return True
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        return False

def test_utils_import():
    """Test utils import"""
    print("Testing utils import...")
    try:
        from utils.dataset import AdBannerDataset
        from utils.losses import CombinedLoss
        from utils.metrics import compute_metrics
        print("✓ Utils import successful")
        return True
    except ImportError as e:
        print(f"✗ Utils import failed: {e}")
        return False

def test_loss_function():
    """Test loss function"""
    print("Testing loss function...")
    try:
        from utils.losses import CombinedLoss
        
        criterion = CombinedLoss()
        
        # Create dummy data
        batch_size = 4
        pred_scores = torch.randn(batch_size, 1)
        pred_boxes = torch.rand(batch_size, 4)
        gt_labels = torch.randint(0, 2, (batch_size,)).float()
        gt_boxes = torch.rand(batch_size, 4)
        
        loss = criterion(pred_scores, pred_boxes, gt_labels, gt_boxes)
        
        print(f"✓ Loss computation successful")
        print(f"  Loss value: {loss.item():.4f}")
        return True
    except Exception as e:
        print(f"✗ Loss computation failed: {e}")
        return False

def test_metrics():
    """Test metrics computation"""
    print("Testing metrics...")
    try:
        from utils.metrics import compute_metrics
        import numpy as np
        
        # Create dummy data
        n_samples = 20
        pred_scores = np.random.random(n_samples)
        pred_boxes = np.random.random((n_samples, 4))
        gt_labels = np.random.randint(0, 2, n_samples)
        gt_boxes = np.random.random((n_samples, 4))
        
        metrics = compute_metrics(pred_scores, pred_boxes, gt_labels, gt_boxes)
        
        print(f"✓ Metrics computation successful")
        print(f"  Accuracy: {metrics['accuracy']:.3f}")
        print(f"  F1 Score: {metrics['f1_score']:.3f}")
        print(f"  Mean IoU: {metrics['mean_iou']:.3f}")
        return True
    except Exception as e:
        print(f"✗ Metrics computation failed: {e}")
        return False

def main():
    """Run all tests"""
    print("Ad Banner Detection System - Test Suite")
    print("=" * 50)
    
    tests = [
        test_model_import,
        test_utils_import,
        test_model_creation,
        test_model_forward,
        test_loss_function,
        test_metrics
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is working correctly.")
        return 0
    else:
        print("❌ Some tests failed. Please check the output above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)