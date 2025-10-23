#!/usr/bin/env python3
"""
Generate comprehensive training data using real templates and football video
"""

import os
import sys
import cv2
import json
import numpy as np
from PIL import Image, ImageEnhance
import random
from tqdm import tqdm
import argparse

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from utils.dataset import SyntheticAdBannerDataset


class FootballDataGenerator:
    """Generate football-specific training data using real templates and video"""
    
    def __init__(self, video_path, templates_dir, output_dir):
        self.video_path = video_path
        self.templates_dir = templates_dir
        self.output_dir = output_dir
        
        # Create output directories
        self.train_dir = os.path.join(output_dir, 'train')
        self.val_dir = os.path.join(output_dir, 'val')
        
        for split in ['train', 'val']:
            os.makedirs(os.path.join(output_dir, split, 'templates'), exist_ok=True)
            os.makedirs(os.path.join(output_dir, split, 'frames'), exist_ok=True)
        
        # Load all templates
        self.templates = self._load_all_templates()
        print(f"Loaded {len(self.templates)} templates from {len(set(t['category'] for t in self.templates))} categories")
    
    def _load_all_templates(self):
        """Load all templates from the templates directory"""
        templates = []
        
        for category in os.listdir(self.templates_dir):
            category_path = os.path.join(self.templates_dir, category)
            
            if not os.path.isdir(category_path) or category.startswith('.'):
                continue
                
            for filename in os.listdir(category_path):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    template_path = os.path.join(category_path, filename)
                    templates.append({
                        'path': template_path,
                        'category': category,
                        'filename': filename,
                        'id': f"{category}_{filename}"
                    })
        
        return templates
    
    def _get_football_field_regions(self, frame_width, frame_height):
        """Define regions where ads commonly appear in football frames"""
        regions = {
            'sideline_top': {
                'area': (0.0, 0.0, 1.0, 0.4),  # Top strip for LED boards
                'scale_range': (0.4, 1.0),  # 40% to 100% of frame width
                'probability': 0.7
            },
            'sideline_bottom': {
                'area': (0.0, 0.6, 1.0, 1.0),  # Bottom strip for LED boards
                'scale_range': (0.4, 1.0),  # 40% to 100% of frame width
                'probability': 0.8
            },
            'corner_left': {
                'area': (0.0, 0.2, 0.5, 0.8),  # Left side - larger area
                'scale_range': (0.3, 0.8),  # 30% to 80% of frame width
                'probability': 0.4
            },
            'corner_right': {
                'area': (0.5, 0.2, 1.0, 0.8),  # Right side - larger area
                'scale_range': (0.3, 0.8),  # 30% to 80% of frame width
                'probability': 0.4
            },
            'center_overlay': {
                'area': (0.1, 0.1, 0.9, 0.9),  # Center area for virtual overlays
                'scale_range': (0.2, 0.7),  # 20% to 70% of frame width
                'probability': 0.3
            }
        }
        return regions
    
    def _place_template_realistically(self, template_img, frame_img, region_info):
        """Place template in a realistic position based on football field regions"""
        frame_h, frame_w = frame_img.shape[:2]
        temp_h, temp_w = template_img.shape[:2]
        
        # Get region parameters
        x_min, y_min, x_max, y_max = region_info['area']
        min_scale, max_scale = region_info['scale_range']
        
        # Convert to pixel coordinates
        region_x_min = int(x_min * frame_w)
        region_y_min = int(y_min * frame_h)
        region_x_max = int(x_max * frame_w)
        region_y_max = int(y_max * frame_h)
        
        region_w = region_x_max - region_x_min
        region_h = region_y_max - region_y_min
        
        # Calculate scale to fit within region
        scale = random.uniform(min_scale, max_scale)
        
        # Scale template relative to FRAME WIDTH directly
        new_w = int(frame_w * scale)  # Direct scaling relative to frame width
        new_h = int(new_w * temp_h / temp_w)  # Maintain aspect ratio
        
        # Ensure template fits in the region
        region_w = region_x_max - region_x_min
        region_h = region_y_max - region_y_min
        
        if new_w <= 0 or new_h <= 0:
            return None, None
            
        # If template is too big for the region, scale it down (but keep it large)
        if new_w > region_w:
            new_w = int(region_w * 0.9)  # Use 90% of region width
            new_h = int(new_w * temp_h / temp_w)
        if new_h > region_h:
            new_h = int(region_h * 0.9)  # Use 90% of region height
            new_w = int(new_h * temp_w / temp_h)
        
        template_resized = cv2.resize(template_img, (new_w, new_h))
        
        # Random position within region
        max_x = max(0, region_x_max - new_w)
        max_y = max(0, region_y_max - new_h)
        min_x = region_x_min
        min_y = region_y_min
        
        if max_x <= min_x or max_y <= min_y:
            return None, None
        
        x = random.randint(min_x, max_x)
        y = random.randint(min_y, max_y)
        
        # Apply some visual effects for realism
        template_resized = self._apply_realistic_effects(template_resized)
        
        # Place template on frame
        result = frame_img.copy()
        
        # Blend with some transparency
        alpha = random.uniform(0.8, 1.0)
        result[y:y+new_h, x:x+new_w] = (
            alpha * template_resized + 
            (1 - alpha) * result[y:y+new_h, x:x+new_w]
        ).astype(np.uint8)
        
        # Calculate normalized bbox
        bbox = np.array([
            x / frame_w,           # x
            y / frame_h,           # y
            new_w / frame_w,       # width
            new_h / frame_h        # height
        ])
        
        return result, bbox
    
    def _apply_realistic_effects(self, template_img):
        """Apply realistic effects to make template look like it belongs in the scene"""
        # Convert to PIL for effects
        template_pil = Image.fromarray(cv2.cvtColor(template_img, cv2.COLOR_BGR2RGB))
        
        # Random brightness adjustment
        enhancer = ImageEnhance.Brightness(template_pil)
        template_pil = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Random contrast adjustment
        enhancer = ImageEnhance.Contrast(template_pil)
        template_pil = enhancer.enhance(random.uniform(0.9, 1.1))
        
        # Convert back to OpenCV format
        result = cv2.cvtColor(np.array(template_pil), cv2.COLOR_RGB2BGR)
        
        # Add slight blur for distance effect
        if random.random() < 0.3:
            result = cv2.GaussianBlur(result, (3, 3), 0)
        
        return result
    
    def extract_frames_from_video(self, num_frames=2000, frame_interval=30):
        """Extract frames from video for training"""
        print(f"Extracting frames from {self.video_path}")
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps
        
        print(f"Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s duration")
        
        # Calculate frame indices to extract
        if num_frames > total_frames // frame_interval:
            frame_indices = list(range(0, total_frames, frame_interval))
        else:
            # Sample evenly across the video
            step = total_frames // num_frames
            frame_indices = list(range(0, total_frames, step))
        
        frame_indices = frame_indices[:num_frames]
        print(f"Will extract {len(frame_indices)} frames")
        
        extracted_frames = []
        
        for i, frame_idx in enumerate(tqdm(frame_indices, desc="Extracting frames")):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                extracted_frames.append(frame)
            
            if len(extracted_frames) >= num_frames:
                break
        
        cap.release()
        print(f"Successfully extracted {len(extracted_frames)} frames")
        return extracted_frames
    
    def generate_training_samples(self, frames, num_samples=5000, positive_ratio=0.7):
        """Generate training samples with realistic ad placement"""
        print(f"Generating {num_samples} training samples...")
        
        annotations = []
        frame_count = 0
        
        # Split into train/val
        train_samples = int(num_samples * 0.8)
        
        for sample_idx in tqdm(range(num_samples), desc="Generating samples"):
            # Choose random frame
            frame = random.choice(frames).copy()
            frame_h, frame_w = frame.shape[:2]
            
            # Decide if positive or negative sample
            is_positive = random.random() < positive_ratio
            
            # Choose split
            split = 'train' if sample_idx < train_samples else 'val'
            
            if is_positive:
                # Choose random template
                template_info = random.choice(self.templates)
                template_img = cv2.imread(template_info['path'])
                
                if template_img is None:
                    continue
                
                # Choose realistic region for placement
                regions = self._get_football_field_regions(frame_w, frame_h)
                
                # Sample region based on probability
                region_probs = [info['probability'] for info in regions.values()]
                region_names = list(regions.keys())
                
                chosen_region = np.random.choice(
                    region_names, 
                    p=np.array(region_probs) / np.sum(region_probs)
                )
                
                # Place template
                result_frame, bbox = self._place_template_realistically(
                    template_img, frame, regions[chosen_region]
                )
                
                if result_frame is None:
                    continue
                
                label = 1
                final_frame = result_frame
                
                # Copy template to split directory
                template_filename = f"{template_info['category']}_{template_info['filename']}"
                template_dest = os.path.join(self.output_dir, split, 'templates', template_filename)
                
                if not os.path.exists(template_dest):
                    template_pil = Image.open(template_info['path']).convert('RGB')
                    template_pil.save(template_dest)
                
            else:
                # Negative sample - just the frame
                label = 0
                bbox = np.array([0.0, 0.0, 0.0, 0.0])
                final_frame = frame
                
                # For negative samples, use any existing template as placeholder
                # (it won't be used since label=0, but we need a valid path)
                template_info = random.choice(self.templates)
                template_filename = f"{template_info['category']}_{template_info['filename']}"
                
                # Copy template to split directory if not exists
                template_dest = os.path.join(self.output_dir, split, 'templates', template_filename)
                if not os.path.exists(template_dest):
                    template_pil = Image.open(template_info['path']).convert('RGB')
                    template_pil.save(template_dest)
            
            # Save frame
            frame_filename = f"frame_{sample_idx:06d}.jpg"
            frame_path = os.path.join(self.output_dir, split, 'frames', frame_filename)
            
            cv2.imwrite(frame_path, final_frame)
            
            # Create annotation
            annotation = {
                'template_id': template_filename,
                'frame_id': frame_filename,
                'label': label,
                'bbox': bbox.tolist()
            }
            
            annotations.append((split, annotation))
        
        # Group annotations by split and save
        train_annotations = [ann for split, ann in annotations if split == 'train']
        val_annotations = [ann for split, ann in annotations if split == 'val']
        
        # Save annotations
        for split, anns in [('train', train_annotations), ('val', val_annotations)]:
            annotations_file = os.path.join(self.output_dir, split, 'annotations.json')
            with open(annotations_file, 'w') as f:
                json.dump({'annotations': anns}, f, indent=2)
        
        print(f"Generated {len(train_annotations)} training and {len(val_annotations)} validation samples")
        print(f"Data saved to {self.output_dir}")
        
        return len(train_annotations), len(val_annotations)
    
    def generate_dataset(self, num_frames=2000, num_samples=5000, positive_ratio=0.7):
        """Complete dataset generation pipeline"""
        print("=== Football Ad Detection Dataset Generation ===")
        
        # Extract frames from video
        frames = self.extract_frames_from_video(num_frames)
        
        # Generate training samples
        train_count, val_count = self.generate_training_samples(
            frames, num_samples, positive_ratio
        )
        
        print(f"\n=== Dataset Generation Complete ===")
        print(f"Training samples: {train_count}")
        print(f"Validation samples: {val_count}")
        print(f"Output directory: {self.output_dir}")
        
        return self.output_dir


def main():
    parser = argparse.ArgumentParser(description='Generate football ad detection dataset')
    parser.add_argument('--video', type=str, default='foot-ball-game.mp4',
                        help='Path to football video file')
    parser.add_argument('--templates', type=str, default='templates',
                        help='Directory containing template subdirectories')
    parser.add_argument('--output', type=str, default='football_training_data',
                        help='Output directory for generated dataset')
    parser.add_argument('--num-frames', type=int, default=2000,
                        help='Number of frames to extract from video')
    parser.add_argument('--num-samples', type=int, default=5000,
                        help='Number of training samples to generate')
    parser.add_argument('--positive-ratio', type=float, default=0.7,
                        help='Ratio of positive samples (with ads)')
    
    args = parser.parse_args()
    
    # Check inputs
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return 1
    
    if not os.path.exists(args.templates):
        print(f"Error: Templates directory not found: {args.templates}")
        return 1
    
    # Generate dataset
    generator = FootballDataGenerator(args.video, args.templates, args.output)
    output_dir = generator.generate_dataset(
        num_frames=args.num_frames,
        num_samples=args.num_samples,
        positive_ratio=args.positive_ratio
    )
    
    print(f"\n🎉 Dataset generation complete!")
    print(f"📁 Data saved to: {output_dir}")
    print(f"\nNext steps:")
    print(f"1. Update your config file to use: {output_dir}")
    print(f"2. Run training: python scripts/train.py --config configs/football_config.json")
    
    return 0


if __name__ == "__main__":
    exit(main())