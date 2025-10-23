#!/usr/bin/env python3
"""
Football Ad Banner Data Collection Helper

This script helps collect and organize data for training ad banner detection
specifically for football games.
"""

import os
import cv2
import json
import numpy as np
from typing import List, Dict, Tuple
import argparse
from datetime import datetime


class FootballDataCollector:
    """Helper class for collecting football ad banner training data"""
    
    def __init__(self, output_dir: str = "football_data"):
        self.output_dir = output_dir
        self.setup_directories()
        
    def setup_directories(self):
        """Create necessary directories"""
        dirs = [
            f"{self.output_dir}/templates",
            f"{self.output_dir}/frames/train", 
            f"{self.output_dir}/frames/val",
            f"{self.output_dir}/annotations"
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def extract_frames_from_video(self, 
                                 video_path: str, 
                                 output_prefix: str,
                                 frame_interval: int = 30,
                                 max_frames: int = 1000) -> List[str]:
        """
        Extract frames from football game video
        
        Args:
            video_path: Path to video file
            output_prefix: Prefix for saved frame files
            frame_interval: Extract every N frames
            max_frames: Maximum frames to extract
            
        Returns:
            List of extracted frame file paths
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}, FPS: {fps}")
        print(f"Extracting every {frame_interval} frames, max {max_frames}")
        
        extracted_frames = []
        frame_count = 0
        extracted_count = 0
        
        while extracted_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                # Save frame
                frame_filename = f"{output_prefix}_frame_{frame_count:06d}.jpg"
                frame_path = os.path.join(f"{self.output_dir}/frames/train", frame_filename)
                
                cv2.imwrite(frame_path, frame)
                extracted_frames.append(frame_filename)
                extracted_count += 1
                
                if extracted_count % 100 == 0:
                    print(f"Extracted {extracted_count} frames...")
            
            frame_count += 1
        
        cap.release()
        print(f"Extraction complete: {len(extracted_frames)} frames saved")
        return extracted_frames
    
    def create_annotation_template(self, 
                                  template_files: List[str],
                                  frame_files: List[str],
                                  game_info: Dict) -> str:
        """
        Create annotation template file for manual labeling
        
        Args:
            template_files: List of template image filenames
            frame_files: List of frame filenames  
            game_info: Game metadata (stadium, lighting, etc.)
            
        Returns:
            Path to created annotation file
        """
        annotations = []
        
        for frame_file in frame_files:
            for template_file in template_files:
                annotation = {
                    "template_id": template_file,
                    "frame_id": frame_file,
                    "label": 0,  # To be manually labeled
                    "bbox": [0.0, 0.0, 0.0, 0.0],  # To be manually annotated
                    "stadium": game_info.get("stadium", "unknown"),
                    "lighting": game_info.get("lighting", "unknown"),
                    "camera_angle": game_info.get("camera_angle", "unknown"),
                    "visibility": "unknown",  # full, partial, occluded, none
                    "confidence": 1.0,  # Annotation confidence
                    "annotated": False  # Flag for completion
                }
                annotations.append(annotation)
        
        # Save annotation template
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        annotation_file = f"{self.output_dir}/annotations/annotations_{timestamp}.json"
        
        with open(annotation_file, 'w') as f:
            json.dump({"annotations": annotations, "game_info": game_info}, f, indent=2)
        
        print(f"Annotation template created: {annotation_file}")
        print(f"Total annotation tasks: {len(annotations)}")
        return annotation_file
    
    def analyze_frame_quality(self, frame_path: str) -> Dict:
        """
        Analyze frame quality for training suitability
        
        Args:
            frame_path: Path to frame image
            
        Returns:
            Quality metrics dictionary
        """
        frame = cv2.imread(frame_path)
        if frame is None:
            return {"error": "Cannot load frame"}
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate metrics
        metrics = {
            "brightness": np.mean(gray),
            "contrast": np.std(gray),
            "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),
            "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
            "aspect_ratio": frame.shape[1] / frame.shape[0]
        }
        
        # Quality assessment
        metrics["quality_score"] = self._calculate_quality_score(metrics)
        metrics["suitable_for_training"] = metrics["quality_score"] > 0.6
        
        return metrics
    
    def _calculate_quality_score(self, metrics: Dict) -> float:
        """Calculate overall quality score (0-1)"""
        score = 0.0
        
        # Brightness score (prefer 50-200 range)
        brightness = metrics["brightness"]
        if 50 <= brightness <= 200:
            score += 0.3
        elif 30 <= brightness <= 220:
            score += 0.2
        
        # Contrast score (prefer >30)
        if metrics["contrast"] > 50:
            score += 0.3
        elif metrics["contrast"] > 30:
            score += 0.2
        
        # Sharpness score (prefer >100)
        if metrics["sharpness"] > 200:
            score += 0.4
        elif metrics["sharpness"] > 100:
            score += 0.3
        elif metrics["sharpness"] > 50:
            score += 0.2
        
        return min(score, 1.0)
    
    def generate_training_config(self, annotation_file: str) -> str:
        """Generate training configuration for football data"""
        config = {
            "project_name": "football_ad_detection",
            "device": "cuda",
            "pretrained": True,
            
            "data": {
                "train_data_dir": f"{self.output_dir}/train",
                "val_data_dir": f"{self.output_dir}/val", 
                "image_size": 224,
                "num_workers": 4
            },
            
            "training": {
                "epochs": 50,
                "batch_size": 16,
                "learning_rate": 0.0005,  # Lower LR for football-specific fine-tuning
                "weight_decay": 0.0001,
                "save_freq": 5
            },
            
            "loss": {
                "detection_weight": 1.0,
                "bbox_weight": 2.0  # Higher weight for precise localization
            },
            
            "paths": {
                "checkpoint_dir": "football_checkpoints"
            },
            
            "logging": {
                "use_wandb": True,
                "log_freq": 10
            },
            
            "football_specific": {
                "led_board_focus": True,
                "curved_display_augmentation": True,
                "motion_blur_simulation": True,
                "lighting_variation": True
            }
        }
        
        config_file = f"{self.output_dir}/football_training_config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        return config_file


def main():
    parser = argparse.ArgumentParser(description='Football Ad Banner Data Collection')
    parser.add_argument('--video', type=str, help='Path to football game video')
    parser.add_argument('--output', type=str, default='football_data', 
                       help='Output directory for collected data')
    parser.add_argument('--templates', type=str, nargs='+',
                       help='Paths to ad banner template images')
    parser.add_argument('--frame-interval', type=int, default=30,
                       help='Extract every N frames from video')
    parser.add_argument('--max-frames', type=int, default=1000,
                       help='Maximum frames to extract')
    parser.add_argument('--stadium', type=str, default='unknown',
                       help='Stadium name')
    parser.add_argument('--lighting', type=str, default='unknown',
                       choices=['daylight', 'floodlight', 'mixed'],
                       help='Lighting conditions')
    
    args = parser.parse_args()
    
    # Create data collector
    collector = FootballDataCollector(args.output)
    
    if args.video:
        # Extract frames from video
        game_prefix = os.path.splitext(os.path.basename(args.video))[0]
        frames = collector.extract_frames_from_video(
            args.video, 
            game_prefix,
            args.frame_interval,
            args.max_frames
        )
        
        # Analyze frame quality
        print("\nAnalyzing frame quality...")
        good_frames = []
        for i, frame_file in enumerate(frames[:10]):  # Sample first 10
            frame_path = os.path.join(f"{args.output}/frames/train", frame_file)
            quality = collector.analyze_frame_quality(frame_path)
            
            if quality["suitable_for_training"]:
                good_frames.append(frame_file)
            
            if i < 5:  # Print details for first 5
                print(f"Frame {frame_file}: Quality Score = {quality['quality_score']:.2f}")
        
        print(f"Suitable frames: {len(good_frames)}/{len(frames[:10])} (sample)")
        
        if args.templates:
            # Copy templates to template directory
            template_files = []
            for template_path in args.templates:
                template_name = os.path.basename(template_path)
                dest_path = os.path.join(f"{args.output}/templates", template_name)
                
                import shutil
                shutil.copy2(template_path, dest_path)
                template_files.append(template_name)
                print(f"Template copied: {template_name}")
            
            # Create annotation template
            game_info = {
                "stadium": args.stadium,
                "lighting": args.lighting,
                "camera_angle": "mixed",
                "video_source": args.video,
                "extraction_date": datetime.now().isoformat()
            }
            
            annotation_file = collector.create_annotation_template(
                template_files, frames, game_info
            )
            
            # Generate training config
            config_file = collector.generate_training_config(annotation_file)
            print(f"Training config generated: {config_file}")
        
        print(f"\nData collection complete!")
        print(f"Next steps:")
        print(f"1. Manually annotate frames using the annotation file")
        print(f"2. Split annotated data into train/val sets")
        print(f"3. Run training with the generated config")
    
    else:
        print("No video file specified. Use --video to extract frames.")
        print("Example usage:")
        print("python football_data_collector.py \\")
        print("  --video game1.mp4 \\")
        print("  --templates nike_banner.jpg adidas_logo.jpg \\")
        print("  --stadium wembley \\")
        print("  --lighting floodlight \\")
        print("  --frame-interval 60")


if __name__ == "__main__":
    main()