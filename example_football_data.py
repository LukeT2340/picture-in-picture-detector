#!/usr/bin/env python3
"""
Example usage script for football ad banner synthetic data generation
"""

import os
import sys
import shutil
from pathlib import Path

def create_sample_templates():
    """Create sample ad banner templates for testing"""
    import cv2
    import numpy as np
    
    templates_dir = Path("sample_templates")
    templates_dir.mkdir(exist_ok=True)
    
    # Create sample ad banners
    banners = [
        {"name": "nike_banner.jpg", "text": "NIKE", "color": (255, 255, 255), "bg": (0, 0, 0)},
        {"name": "adidas_banner.jpg", "text": "ADIDAS", "color": (255, 255, 255), "bg": (0, 50, 150)},
        {"name": "pepsi_banner.jpg", "text": "PEPSI", "color": (255, 255, 255), "bg": (0, 100, 200)},
        {"name": "coca_cola_banner.jpg", "text": "COCA COLA", "color": (255, 255, 255), "bg": (0, 0, 200)},
    ]
    
    for banner in banners:
        # Create banner image
        img = np.full((150, 400, 3), banner["bg"], dtype=np.uint8)
        
        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2
        thickness = 3
        
        # Get text size to center it
        text_size = cv2.getTextSize(banner["text"], font, font_scale, thickness)[0]
        text_x = (img.shape[1] - text_size[0]) // 2
        text_y = (img.shape[0] + text_size[1]) // 2
        
        cv2.putText(img, banner["text"], (text_x, text_y), font, font_scale, banner["color"], thickness)
        
        # Add border
        cv2.rectangle(img, (0, 0), (img.shape[1]-1, img.shape[0]-1), (255, 255, 255), 2)
        
        # Save
        banner_path = templates_dir / banner["name"]
        cv2.imwrite(str(banner_path), img)
    
    print(f"✅ Created {len(banners)} sample templates in {templates_dir}")
    return str(templates_dir)

def create_sample_video():
    """Create a sample football video for testing"""
    import cv2
    import numpy as np
    
    video_path = "sample_football_video.mp4"
    
    # Video properties
    fps = 30
    duration = 5  # seconds
    width, height = 1280, 720
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    
    total_frames = fps * duration
    
    for frame_num in range(total_frames):
        # Create football field-like background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Green field
        frame[:, :] = (34, 139, 34)  # Forest green
        
        # Add field lines
        cv2.line(frame, (0, height//2), (width, height//2), (255, 255, 255), 3)  # Center line
        cv2.rectangle(frame, (50, 200), (width-50, height-200), (255, 255, 255), 2)  # Field boundary
        
        # Add some moving elements (simulated players)
        for i in range(5):
            x = int((frame_num * 5 + i * 200) % width)
            y = int(height//2 + 50 * np.sin(frame_num * 0.1 + i))
            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)  # Red players
        
        # Add stadium-like background
        cv2.rectangle(frame, (0, 0), (width, 150), (100, 100, 100), -1)  # Top stands
        cv2.rectangle(frame, (0, height-100), (width, 100), (100, 100, 100), -1)  # Bottom stands
        
        out.write(frame)
    
    out.release()
    print(f"✅ Created sample football video: {video_path}")
    return video_path

def run_example():
    """Run the complete example"""
    print("🏈 Football Ad Banner Synthetic Data Generation Example")
    print("=" * 60)
    
    # Check if we have the necessary imports
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except ImportError as e:
        print(f"❌ Missing required library: {e}")
        print("Please install with: pip install opencv-python numpy pillow")
        return
    
    # Create sample data
    print("1. Creating sample templates...")
    templates_dir = create_sample_templates()
    
    print("2. Creating sample football video...")
    video_path = create_sample_video()
    
    # Run the synthetic data generator
    print("3. Generating synthetic training data...")
    
    output_dir = "football_synthetic_data"
    
    # Import and run our generator
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    try:
        from generate_football_data import FootballAdSynthesizer
        
        synthesizer = FootballAdSynthesizer(
            templates_dir=templates_dir,
            video_path=video_path,
            output_dir=output_dir,
            frames_per_template=20,  # Small number for demo
            positive_ratio=0.7
        )
        
        synthesizer.generate_dataset()
        
        print("\n✅ Example completed successfully!")
        print(f"📁 Generated dataset: {output_dir}")
        print(f"📁 Sample templates: {templates_dir}")
        print(f"🎥 Sample video: {video_path}")
        
        # Show summary
        train_annotations = output_dir + "/train/annotations.json"
        if os.path.exists(train_annotations):
            import json
            with open(train_annotations) as f:
                data = json.load(f)
            print(f"📊 Training samples: {len(data['annotations'])}")
        
        print("\n🚀 Next steps:")
        print("1. Replace sample templates with your real ad banner images")
        print("2. Replace sample video with real football game footage")
        print("3. Run: python generate_football_data.py --templates real_templates/ --video real_game.mp4 --output dataset/")
        
    except Exception as e:
        print(f"❌ Error running generator: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_example()