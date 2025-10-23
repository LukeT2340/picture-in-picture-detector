#!/usr/bin/env python3
"""
Football Ad Banner Detection - Quick Start Script

This script provides a complete workflow for football ad banner detection,
from data preparation to training and inference.
"""

import os
import sys
import argparse
from datetime import datetime

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


def create_football_demo_data():
    """Create demo data specifically for football ad detection"""
    print("Creating football-specific demo data...")
    
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import json
    
    # Create directories
    os.makedirs("football_demo/train/templates", exist_ok=True)
    os.makedirs("football_demo/train/frames", exist_ok=True)
    os.makedirs("football_demo/val/templates", exist_ok=True)
    os.makedirs("football_demo/val/frames", exist_ok=True)
    
    # Create realistic football ad templates
    templates = [
        {"name": "nike_swoosh", "color": "white", "bg": "black", "text": "NIKE"},
        {"name": "adidas_stripes", "color": "black", "bg": "white", "text": "adidas"},
        {"name": "emirates_red", "color": "white", "bg": "red", "text": "Emirates"}
    ]
    
    for template_info in templates:
        # Create template image (LED board style)
        template = Image.new('RGB', (200, 60), color=template_info['bg'])
        draw = ImageDraw.Draw(template)
        
        # Add brand text
        try:
            # Try to use a nice font, fall back to default
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
        except:
            font = ImageFont.load_default()
        
        text = template_info['text']
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (200 - text_width) // 2
        y = (60 - text_height) // 2
        draw.text((x, y), text, fill=template_info['color'], font=font)
        
        # Save template
        template_file = f"{template_info['name']}.jpg"
        template.save(f"football_demo/train/templates/{template_file}")
        template.save(f"football_demo/val/templates/{template_file}")
    
    # Create realistic football frames
    annotations_train = []
    annotations_val = []
    
    for split, annotations_list in [("train", annotations_train), ("val", annotations_val)]:
        for i in range(20):  # More samples for football
            # Create football field background
            frame = Image.new('RGB', (800, 450), color='green')  # Football field green
            draw = ImageDraw.Draw(frame)
            
            # Add field markings
            draw.rectangle([50, 50, 750, 400], outline='white', width=3)  # Field boundary
            draw.line([400, 50, 400, 400], fill='white', width=2)  # Center line
            draw.ellipse([350, 200, 450, 250], outline='white', width=2)  # Center circle
            
            # Add goal posts
            draw.rectangle([45, 150, 55, 300], fill='white')  # Left goal
            draw.rectangle([745, 150, 755, 300], fill='white')  # Right goal
            
            # Simulate LED board placement (bottom of frame, like real stadiums)
            led_board_y = 380
            led_board_height = 60
            
            # Randomly place ads (60% chance)
            has_banner = np.random.random() > 0.4
            
            if has_banner:
                # Choose random template
                template_info = np.random.choice(templates)
                template_name = f"{template_info['name']}.jpg"
                
                # Random position along LED board
                board_sections = 4  # Divide LED board into sections
                section_width = 700 // board_sections
                section_idx = np.random.randint(0, board_sections)
                
                x = 50 + section_idx * section_width + np.random.randint(0, section_width - 200)
                y = led_board_y
                
                # Place the ad banner
                banner_region = Image.new('RGB', (200, 60), color=template_info['bg'])
                banner_draw = ImageDraw.Draw(banner_region)
                
                # Recreate the banner content
                try:
                    font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
                except:
                    font = ImageFont.load_default()
                
                text = template_info['text']
                bbox = banner_draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                text_x = (200 - text_width) // 2
                text_y = (60 - text_height) // 2
                banner_draw.text((text_x, text_y), text, fill=template_info['color'], font=font)
                
                # Paste banner onto frame
                frame.paste(banner_region, (x, y))
                
                # Calculate normalized bbox
                bbox = [x/800, y/450, 200/800, 60/450]  # [x, y, w, h] normalized
                label = 1
            else:
                # No banner case
                template_name = np.random.choice(templates)['name'] + '.jpg'
                bbox = [0.0, 0.0, 0.0, 0.0]
                label = 0
            
            # Add some "players" (simple colored rectangles)
            for _ in range(np.random.randint(2, 8)):
                player_x = np.random.randint(100, 700)
                player_y = np.random.randint(100, 350)
                player_color = np.random.choice(['red', 'blue', 'yellow', 'white'])
                draw.rectangle([player_x, player_y, player_x+20, player_y+40], fill=player_color)
            
            # Save frame
            frame_file = f"football_frame_{i:03d}.jpg"
            frame.save(f"football_demo/{split}/frames/{frame_file}")
            
            # Add annotation
            annotations_list.append({
                "template_id": template_name,
                "frame_id": frame_file,
                "label": label,
                "bbox": bbox,
                "stadium": "demo_stadium",
                "lighting": "floodlight",
                "camera_angle": "wide",
                "visibility": "full" if label == 1 else "none",
                "annotated": True
            })
    
    # Save annotations
    for split, annotations_list in [("train", annotations_train), ("val", annotations_val)]:
        with open(f"football_demo/{split}/annotations.json", 'w') as f:
            json.dump({"annotations": annotations_list}, f, indent=2)
    
    print(f"Created football demo data:")
    print(f"  Training samples: {len(annotations_train)}")
    print(f"  Validation samples: {len(annotations_val)}")
    print(f"  Templates: {len(templates)}")


def create_football_config():
    """Create football-specific training configuration"""
    config = {
        "project_name": "football_ad_detection",
        "device": "cpu",  # Change to "cuda" if you have GPU
        "pretrained": True,
        
        "data": {
            "train_data_dir": "football_demo/train",
            "val_data_dir": "football_demo/val",
            "image_size": 224,
            "num_workers": 0
        },
        
        "training": {
            "epochs": 10,  # More epochs for better football performance
            "batch_size": 8,  # Smaller batch for CPU training
            "learning_rate": 0.0005,  # Lower LR for fine-tuning
            "weight_decay": 0.0001,
            "save_freq": 2
        },
        
        "loss": {
            "detection_weight": 1.0,
            "bbox_weight": 2.0  # Higher weight for precise LED board localization
        },
        
        "paths": {
            "checkpoint_dir": "football_checkpoints"
        },
        
        "logging": {
            "use_wandb": False,
            "log_freq": 5
        },
        
        "football_specific": {
            "led_board_focus": True,
            "temporal_consistency": True,
            "occlusion_robustness": True
        }
    }
    
    os.makedirs("football_configs", exist_ok=True)
    config_file = "football_configs/football_train_config.json"
    
    import json
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Football training config created: {config_file}")
    return config_file


def train_football_model(config_file):
    """Train the model on football data"""
    print(f"Training football ad detection model...")
    print(f"Config: {config_file}")
    
    # Import and run training
    try:
        from scripts.train import main as train_main
        import sys
        
        # Set command line args for training script
        original_argv = sys.argv
        sys.argv = ['train.py', '--config', config_file]
        
        train_main()
        
        # Restore original argv
        sys.argv = original_argv
        
        print("Training completed successfully!")
        return True
        
    except Exception as e:
        print(f"Training failed: {e}")
        return False


def test_football_inference():
    """Test inference on football demo data"""
    print("Testing football ad detection inference...")
    
    # Check if model exists
    model_path = "football_checkpoints/latest.pth"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please run training first.")
        return False
    
    # Test on demo data
    template_path = "football_demo/val/templates/nike_swoosh.jpg"
    frame_path = "football_demo/val/frames/football_frame_001.jpg"
    output_dir = "football_results"
    
    if not os.path.exists(template_path) or not os.path.exists(frame_path):
        print("Demo data not found. Please create demo data first.")
        return False
    
    try:
        from scripts.inference import AdBannerInference
        
        # Initialize detector
        detector = AdBannerInference(model_path, device='cpu')
        
        # Run detection
        result = detector.detect_single(template_path, frame_path, threshold=0.5)
        
        # Print results
        print(f"\nFootball Ad Detection Results:")
        print(f"  Template: {os.path.basename(template_path)}")
        print(f"  Frame: {os.path.basename(frame_path)}")
        print(f"  Detected: {result['detected']}")
        print(f"  Confidence: {result['detection_score']:.3f}")
        print(f"  Bounding Box: {result['bbox_normalized']}")
        
        # Save visualization
        os.makedirs(output_dir, exist_ok=True)
        from PIL import Image
        frame_image = Image.open(frame_path)
        vis_path = os.path.join(output_dir, 'football_detection.jpg')
        detector.visualize_detection(frame_image, result, vis_path)
        
        print(f"  Visualization saved: {vis_path}")
        return True
        
    except Exception as e:
        print(f"Inference failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Football Ad Banner Detection - Quick Start')
    parser.add_argument('--mode', type=str, 
                       choices=['demo', 'train', 'inference', 'all'],
                       default='all',
                       help='Mode to run')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    
    args = parser.parse_args()
    
    print("🏈 Football Ad Banner Detection - Quick Start")
    print("=" * 50)
    
    success = True
    
    if args.mode in ['demo', 'all']:
        print("\n📁 Creating Football Demo Data...")
        create_football_demo_data()
    
    if args.mode in ['train', 'all']:
        print("\n⚙️ Setting up Training Configuration...")
        config_file = create_football_config()
        
        # Update epochs if specified
        if args.epochs != 10:
            import json
            with open(config_file, 'r') as f:
                config = json.load(f)
            config['training']['epochs'] = args.epochs
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
        
        print(f"\n🚀 Training Model for {args.epochs} epochs...")
        success = train_football_model(config_file)
    
    if success and args.mode in ['inference', 'all']:
        print("\n🔍 Testing Inference...")
        test_football_inference()
    
    print("\n" + "=" * 50)
    if success:
        print("✅ Football Ad Detection Setup Complete!")
        print("\nNext steps for real football data:")
        print("1. Collect football game videos")
        print("2. Extract frames using football_data_collector.py")
        print("3. Manually annotate LED board locations")
        print("4. Train on your specific ad banners")
        print("5. Deploy for real-time detection")
    else:
        print("❌ Setup failed. Check error messages above.")
    
    print(f"\nFor production use:")
    print(f"- Use GPU: Change 'device': 'cuda' in config")
    print(f"- More data: Collect 5000+ real football frames")
    print(f"- Higher epochs: Train for 50+ epochs")
    print(f"- Larger batch: Increase batch_size to 16-32")


if __name__ == "__main__":
    main()