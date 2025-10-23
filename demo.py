#!/usr/bin/env python3
"""
Demo script for Ad Banner Detection

This script demonstrates how to use the ad banner detection system
for training and inference. It includes examples of data preparation,
training, and inference.
"""

import os
import torch
import json
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

def create_demo_data():
    """Create synthetic demo data for testing"""
    print("Creating demo data...")
    
    # Create directories
    os.makedirs("demo_data/train/templates", exist_ok=True)
    os.makedirs("demo_data/train/frames", exist_ok=True)
    os.makedirs("demo_data/val/templates", exist_ok=True)
    os.makedirs("demo_data/val/frames", exist_ok=True)
    
    # Create dummy template image (red rectangle)
    template = Image.new('RGB', (100, 50), color='red')
    draw = ImageDraw.Draw(template)
    draw.text((10, 15), "DEMO AD", fill='white')
    template.save("demo_data/train/templates/demo_template.jpg")
    template.save("demo_data/val/templates/demo_template.jpg")
    
    # Create dummy frame images
    annotations_train = []
    annotations_val = []
    
    for split, annotations_list in [("train", annotations_train), ("val", annotations_val)]:
        for i in range(10):
            # Create background
            frame = Image.new('RGB', (400, 300), color='lightblue')
            draw = ImageDraw.Draw(frame)
            
            # Add some random elements
            draw.rectangle([50, 50, 150, 100], fill='yellow')
            draw.text((200, 150), "Background", fill='black')
            
            # Randomly place template (50% chance)
            has_banner = np.random.random() > 0.5
            
            if has_banner:
                # Place template randomly
                x = np.random.randint(0, 300)
                y = np.random.randint(0, 250)
                
                # Paste template
                frame.paste(template, (x, y))
                
                # Calculate normalized bbox
                bbox = [x/400, y/300, 100/400, 50/300]  # [x, y, w, h] normalized
                label = 1
            else:
                bbox = [0.0, 0.0, 0.0, 0.0]
                label = 0
            
            # Save frame
            frame_path = f"demo_data/{split}/frames/demo_frame_{i:03d}.jpg"
            frame.save(frame_path)
            
            # Add annotation
            annotations_list.append({
                "template_id": "demo_template.jpg",
                "frame_id": f"demo_frame_{i:03d}.jpg",
                "label": label,
                "bbox": bbox
            })
    
    # Save annotations
    for split, annotations_list in [("train", annotations_train), ("val", annotations_val)]:
        with open(f"demo_data/{split}/annotations.json", 'w') as f:
            json.dump({"annotations": annotations_list}, f, indent=2)
    
    print(f"Created demo data with {len(annotations_train)} training and {len(annotations_val)} validation samples")


def demo_training():
    """Demonstrate training process"""
    print("\n" + "="*50)
    print("TRAINING DEMO")
    print("="*50)
    
    # Create demo configuration
    config = {
        "project_name": "ad_banner_demo",
        "device": "cpu",  # Use CPU for demo
        "pretrained": True,
        "train_data_dir": "demo_data/train",
        "val_data_dir": "demo_data/val",
        "image_size": 224,
        "batch_size": 2,  # Small batch for demo
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 3,  # Few epochs for demo
        "detection_weight": 1.0,
        "bbox_weight": 1.0,
        "checkpoint_dir": "demo_checkpoints",
        "save_freq": 1,
        "num_workers": 0,  # No multiprocessing for demo
        "use_wandb": False
    }
    
    # Save config
    os.makedirs("demo_configs", exist_ok=True)
    with open("demo_configs/demo_config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    print("Demo configuration created at demo_configs/demo_config.json")
    print("\nTo run training, execute:")
    print("python scripts/train.py --config demo_configs/demo_config.json")
    
    # Test model creation
    try:
        from models.ad_banner_detector import create_model
        model = create_model(pretrained=False)  # Don't download weights for demo
        print(f"\nModel created successfully!")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test forward pass
        template = torch.randn(1, 3, 224, 224)
        frame = torch.randn(1, 3, 224, 224)
        
        with torch.no_grad():
            scores, bboxes = model(template, frame)
            print(f"Output shapes - Scores: {scores.shape}, Bboxes: {bboxes.shape}")
        
    except ImportError as e:
        print(f"\nCould not test model creation: {e}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")


def demo_inference():
    """Demonstrate inference process"""
    print("\n" + "="*50)
    print("INFERENCE DEMO")
    print("="*50)
    
    # Check if demo model exists
    model_path = "demo_checkpoints/best.pth"
    if not os.path.exists(model_path):
        print(f"Demo model not found at {model_path}")
        print("Please train the model first using the training demo.")
        print("\nFor inference demo with a pretrained model, you would run:")
        print("python scripts/inference.py \\")
        print("    --model demo_checkpoints/best.pth \\")
        print("    --template demo_data/train/templates/demo_template.jpg \\")
        print("    --input demo_data/val/frames/demo_frame_001.jpg \\")
        print("    --output demo_results/ \\")
        print("    --threshold 0.5 \\")
        print("    --visualize")
        return
    
    try:
        from scripts.inference import AdBannerInference
        
        # Initialize detector
        detector = AdBannerInference(model_path, device='cpu')
        
        # Run inference on demo data
        template_path = "demo_data/train/templates/demo_template.jpg"
        frame_path = "demo_data/val/frames/demo_frame_001.jpg"
        
        if os.path.exists(template_path) and os.path.exists(frame_path):
            result = detector.detect_single(template_path, frame_path, threshold=0.5)
            
            print(f"Detection result:")
            print(f"  Detected: {result['detected']}")
            print(f"  Score: {result['detection_score']:.4f}")
            print(f"  Bounding box: {result['bbox_normalized']}")
            
            # Create visualization
            os.makedirs("demo_results", exist_ok=True)
            frame_image = Image.open(frame_path)
            vis_image = detector.visualize_detection(frame_image, result, "demo_results/demo_detection.jpg")
            print(f"Visualization saved to demo_results/demo_detection.jpg")
        
        else:
            print("Demo data not found. Please run create_demo_data() first.")
            
    except ImportError as e:
        print(f"Could not run inference demo: {e}")
        print("Make sure all dependencies are installed.")


def demo_dataset():
    """Demonstrate dataset usage"""
    print("\n" + "="*50)
    print("DATASET DEMO")
    print("="*50)
    
    try:
        from utils.dataset import AdBannerDataset
        
        # Test dataset loading
        if os.path.exists("demo_data/train"):
            dataset = AdBannerDataset("demo_data/train", image_size=224, augment=False)
            print(f"Dataset created with {len(dataset)} samples")
            
            # Get a sample
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"Sample keys: {list(sample.keys())}")
                print(f"Template shape: {sample['template_image'].shape}")
                print(f"Frame shape: {sample['frame_image'].shape}")
                print(f"Label: {sample['label'].item()}")
                print(f"Bbox: {sample['bbox'].numpy()}")
        else:
            print("Demo data not found. Please run create_demo_data() first.")
            
    except ImportError as e:
        print(f"Could not test dataset: {e}")


def main():
    """Run all demos"""
    print("Ad Banner Detection System Demo")
    print("="*50)
    
    # Create demo data
    create_demo_data()
    
    # Test dataset
    demo_dataset()
    
    # Demo training setup
    demo_training()
    
    # Demo inference setup
    demo_inference()
    
    print("\n" + "="*50)
    print("DEMO COMPLETE")
    print("="*50)
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Prepare your own data following the format in demo_data/")
    print("3. Configure training parameters in configs/train_config.json")
    print("4. Run training: python scripts/train.py --config configs/train_config.json")
    print("5. Run inference: python scripts/inference.py --model checkpoints/best.pth ...")
    print("\nFor more details, see README.md")


if __name__ == "__main__":
    main()