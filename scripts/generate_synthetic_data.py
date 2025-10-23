#!/usr/bin/env python3
"""
Generate synthetic training data for football ad banner detection.

This script places ad banner templates onto football video frames with realistic
scaling and positioning to create training data.
"""

import os
import cv2
import json
import numpy as np
from PIL import Image, ImageEnhance
import argparse
import random
from typing import List, Dict, Tuple
from tqdm import tqdm


class FootballSyntheticDataGenerator:
    """Generate synthetic training data for football ad detection"""
    
    def __init__(self, 
                 templates_dir: str,
                 video_path: str,
                 output_dir: str,
                 train_ratio: float = 0.8):
        
        self.templates_dir = templates_dir
        self.video_path = video_path
        self.output_dir = output_dir
        self.train_ratio = train_ratio
        
        # Create output directories
        self.setup_directories()
        
        # Load templates
        self.templates = self.load_templates()
        print(f"Loaded {len(self.templates)} templates")
        
    def setup_directories(self):
        """Create output directory structure"""
        dirs = [
            f"{self.output_dir}/train/templates",
            f"{self.output_dir}/train/frames", 
            f"{self.output_dir}/val/templates",
            f"{self.output_dir}/val/frames"
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
            
    def load_templates(self) -> List[np.ndarray]:
        """Load all template images"""
        templates = []
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        for filename in os.listdir(self.templates_dir):
            if any(filename.lower().endswith(ext) for ext in extensions):
                template_path = os.path.join(self.templates_dir, filename)
                template = cv2.imread(template_path)
                if template is not None:
                    templates.append({
                        'image': template,
                        'filename': filename,
                        'path': template_path
                    })
                    
        if not templates:
            raise ValueError(f"No valid template images found in {self.templates_dir}")
            
        return templates
    
    def get_optimal_placement_zones(self, frame_shape: Tuple[int, int]) -> List[Dict]:
        """
        Define optimal zones for ad banner placement in football frames.
        Football ads typically appear in specific areas.
        """
        height, width = frame_shape
        
        zones = [
            # Perimeter LED boards (bottom of frame)
            {
                'name': 'bottom_perimeter',
                'x_range': (0.05, 0.95),
                'y_range': (0.6, 0.95),
                'scale_range': (0.4, 1.0),  # Much larger - 40% to 100% of frame width
                'weight': 0.4  # Higher probability
            },
            # Side perimeter boards
            {
                'name': 'left_perimeter', 
                'x_range': (0.0, 0.4),
                'y_range': (0.2, 0.9),
                'scale_range': (0.3, 0.8),  # 30% to 80% of frame width
                'weight': 0.2
            },
            {
                'name': 'right_perimeter',
                'x_range': (0.6, 1.0), 
                'y_range': (0.2, 0.9),
                'scale_range': (0.3, 0.8),  # 30% to 80% of frame width
                'weight': 0.2
            },
            # Top advertising (rare but possible)
            {
                'name': 'top_area',
                'x_range': (0.1, 0.9),
                'y_range': (0.05, 0.4),
                'scale_range': (0.3, 0.9),  # 30% to 90% of frame width
                'weight': 0.1
            },
            # Corner areas and general placement
            {
                'name': 'corner_areas',
                'x_range': (0.0, 1.0),
                'y_range': (0.0, 1.0), 
                'scale_range': (0.2, 0.7),  # 20% to 70% of frame width
                'weight': 0.1
            }
        ]
        
        return zones
    
    def select_placement_zone(self, zones: List[Dict]) -> Dict:
        """Select a placement zone based on weights"""
        weights = [zone['weight'] for zone in zones]
        selected_zone = random.choices(zones, weights=weights)[0]
        return selected_zone
    
    def place_template_on_frame(self, 
                               frame: np.ndarray, 
                               template_data: Dict) -> Tuple[np.ndarray, Dict]:
        """
        Place template on frame with realistic scaling and positioning
        
        Returns:
            result_frame: Frame with template placed
            annotation: Annotation data for the placement
        """
        frame_height, frame_width = frame.shape[:2]
        template = template_data['image'].copy()
        
        # Get placement zones
        zones = self.get_optimal_placement_zones((frame_height, frame_width))
        selected_zone = self.select_placement_zone(zones)
        
        # Calculate template scale (relative to frame width)
        min_scale, max_scale = selected_zone['scale_range']
        scale_factor = random.uniform(min_scale, max_scale)
        
        # Calculate new template size
        template_height, template_width = template.shape[:2]
        new_width = int(frame_width * scale_factor)
        new_height = int((new_width * template_height) / template_width)
        
        # Ensure template doesn't exceed frame bounds (allow up to 95% of frame height)
        if new_height > frame_height * 0.95:
            new_height = int(frame_height * 0.95)
            new_width = int((new_height * template_width) / template_height)
        
        # Resize template
        template_resized = cv2.resize(template, (new_width, new_height))
        
        # Determine position based on selected zone
        x_min, x_max = selected_zone['x_range']
        y_min, y_max = selected_zone['y_range']
        
        # Calculate valid position ranges
        valid_x_start = int(x_min * frame_width)
        valid_x_end = min(int(x_max * frame_width), frame_width - new_width)
        valid_y_start = int(y_min * frame_height)
        valid_y_end = min(int(y_max * frame_height), frame_height - new_height)
        
        # Ensure valid ranges
        if valid_x_end <= valid_x_start:
            valid_x_start = 0
            valid_x_end = max(1, frame_width - new_width)
        if valid_y_end <= valid_y_start:
            valid_y_start = 0 
            valid_y_end = max(1, frame_height - new_height)
            
        # Random position within valid range
        x = random.randint(valid_x_start, valid_x_end)
        y = random.randint(valid_y_start, valid_y_end)
        
        # Apply realistic effects to template
        template_processed = self.apply_realistic_effects(template_resized, selected_zone)
        
        # Place template on frame
        result_frame = frame.copy()
        
        # Blend template with background for realism
        alpha = random.uniform(0.85, 1.0)  # Mostly opaque
        
        # Simple alpha blending
        roi = result_frame[y:y+new_height, x:x+new_width]
        blended = cv2.addWeighted(template_processed, alpha, roi, 1-alpha, 0)
        result_frame[y:y+new_height, x:x+new_width] = blended
        
        # Create annotation
        annotation = {
            'template_id': template_data['filename'],
            'bbox': [
                x / frame_width,          # x (normalized)
                y / frame_height,         # y (normalized) 
                new_width / frame_width,  # width (normalized)
                new_height / frame_height # height (normalized)
            ],
            'zone': selected_zone['name'],
            'scale_factor': scale_factor,
            'alpha': alpha
        }
        
        return result_frame, annotation
    
    def apply_realistic_effects(self, template: np.ndarray, zone: Dict) -> np.ndarray:
        """Apply realistic effects to make template look natural in the scene"""
        template_pil = Image.fromarray(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
        
        # Random brightness adjustment
        brightness_factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Brightness(template_pil)
        template_pil = enhancer.enhance(brightness_factor)
        
        # Random contrast adjustment  
        contrast_factor = random.uniform(0.9, 1.1)
        enhancer = ImageEnhance.Contrast(template_pil)
        template_pil = enhancer.enhance(contrast_factor)
        
        # Zone-specific effects
        if zone['name'] in ['bottom_perimeter', 'left_perimeter', 'right_perimeter']:
            # LED boards tend to be brighter
            brightness_factor = random.uniform(1.0, 1.3)
            enhancer = ImageEnhance.Brightness(template_pil)
            template_pil = enhancer.enhance(brightness_factor)
        
        # Convert back to OpenCV format
        template_processed = cv2.cvtColor(np.array(template_pil), cv2.COLOR_RGB2BGR)
        
        return template_processed
    
    def extract_frames_from_video(self, 
                                 frame_interval: int = 30,
                                 max_frames: int = None) -> List[np.ndarray]:
        """Extract frames from video"""
        print(f"Extracting frames from {self.video_path}")
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video has {total_frames} total frames")
        
        frames = []
        frame_count = 0
        extracted_count = 0
        
        pbar = tqdm(total=min(max_frames or float('inf'), total_frames // frame_interval))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                frames.append(frame.copy())
                extracted_count += 1
                pbar.update(1)
                
                if max_frames and extracted_count >= max_frames:
                    break
                    
            frame_count += 1
        
        cap.release()
        pbar.close()
        
        print(f"Extracted {len(frames)} frames")
        return frames
    
    def generate_dataset(self, 
                        num_samples: int = 1000,
                        positive_ratio: float = 0.7,
                        frame_interval: int = 30) -> Dict:
        """
        Generate complete synthetic dataset
        
        Args:
            num_samples: Total number of samples to generate
            positive_ratio: Ratio of positive samples (with ads)
            frame_interval: Extract every N frames from video
        """
        print(f"Generating {num_samples} samples with {positive_ratio:.0%} positive ratio")
        
        # Extract frames from video
        max_frames_needed = int(num_samples * 1.2)  # Extract extra frames
        frames = self.extract_frames_from_video(frame_interval, max_frames_needed)
        
        if len(frames) < num_samples:
            print(f"Warning: Only extracted {len(frames)} frames, requested {num_samples}")
            num_samples = len(frames)
        
        # Calculate split
        num_train = int(num_samples * self.train_ratio)
        num_val = num_samples - num_train
        
        # Generate annotations
        train_annotations = []
        val_annotations = []
        
        # Copy templates to output directories
        for template_data in self.templates:
            template_filename = template_data['filename']
            template_image = template_data['image']
            
            # Save to train templates
            train_template_path = os.path.join(self.output_dir, 'train', 'templates', template_filename)
            cv2.imwrite(train_template_path, template_image)
            
            # Save to val templates  
            val_template_path = os.path.join(self.output_dir, 'val', 'templates', template_filename)
            cv2.imwrite(val_template_path, template_image)
        
        print("Generating training samples...")
        for i in tqdm(range(num_train)):
            frame = frames[i % len(frames)]
            frame_filename = f"frame_{i:06d}.jpg"
            
            # Decide if positive or negative sample
            is_positive = random.random() < positive_ratio
            
            if is_positive:
                # Place template on frame
                template_data = random.choice(self.templates)
                result_frame, bbox_annotation = self.place_template_on_frame(frame, template_data)
                
                annotation = {
                    'template_id': template_data['filename'],
                    'frame_id': frame_filename,
                    'label': 1,
                    'bbox': bbox_annotation['bbox']
                }
            else:
                # Negative sample (no template)
                result_frame = frame
                annotation = {
                    'template_id': random.choice(self.templates)['filename'],  # Random template for pairing
                    'frame_id': frame_filename,
                    'label': 0,
                    'bbox': [0.0, 0.0, 0.0, 0.0]
                }
            
            # Save frame
            frame_path = os.path.join(self.output_dir, 'train', 'frames', frame_filename)
            cv2.imwrite(frame_path, result_frame)
            
            train_annotations.append(annotation)
        
        print("Generating validation samples...")
        for i in tqdm(range(num_val)):
            frame_idx = num_train + i
            frame = frames[frame_idx % len(frames)]
            frame_filename = f"frame_{i:06d}.jpg"
            
            # Decide if positive or negative sample
            is_positive = random.random() < positive_ratio
            
            if is_positive:
                # Place template on frame
                template_data = random.choice(self.templates)
                result_frame, bbox_annotation = self.place_template_on_frame(frame, template_data)
                
                annotation = {
                    'template_id': template_data['filename'],
                    'frame_id': frame_filename,
                    'label': 1,
                    'bbox': bbox_annotation['bbox']
                }
            else:
                # Negative sample
                result_frame = frame
                annotation = {
                    'template_id': random.choice(self.templates)['filename'],
                    'frame_id': frame_filename,
                    'label': 0,
                    'bbox': [0.0, 0.0, 0.0, 0.0]
                }
            
            # Save frame
            frame_path = os.path.join(self.output_dir, 'val', 'frames', frame_filename)
            cv2.imwrite(frame_path, result_frame)
            
            val_annotations.append(annotation)
        
        # Save annotations
        train_annotation_data = {'annotations': train_annotations}
        val_annotation_data = {'annotations': val_annotations}
        
        train_annotation_file = os.path.join(self.output_dir, 'train', 'annotations.json')
        val_annotation_file = os.path.join(self.output_dir, 'val', 'annotations.json')
        
        with open(train_annotation_file, 'w') as f:
            json.dump(train_annotation_data, f, indent=2)
            
        with open(val_annotation_file, 'w') as f:
            json.dump(val_annotation_data, f, indent=2)
        
        stats = {
            'total_samples': num_samples,
            'train_samples': num_train,
            'val_samples': num_val,
            'positive_ratio': positive_ratio,
            'templates_used': len(self.templates),
            'train_positive': sum(1 for a in train_annotations if a['label'] == 1),
            'val_positive': sum(1 for a in val_annotations if a['label'] == 1)
        }
        
        print("\n" + "="*50)
        print("DATASET GENERATION COMPLETE")
        print("="*50)
        print(f"Total samples: {stats['total_samples']}")
        print(f"Training samples: {stats['train_samples']} ({stats['train_positive']} positive)")
        print(f"Validation samples: {stats['val_samples']} ({stats['val_positive']} positive)")
        print(f"Templates used: {stats['templates_used']}")
        print(f"Output directory: {self.output_dir}")
        
        return stats


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic football ad banner training data')
    parser.add_argument('--templates-dir', type=str, required=True,
                       help='Directory containing ad banner templates')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to football game video')
    parser.add_argument('--output-dir', type=str, default='football_synthetic_data',
                       help='Output directory for generated dataset')
    parser.add_argument('--num-samples', type=int, default=1000,
                       help='Total number of samples to generate')
    parser.add_argument('--positive-ratio', type=float, default=0.7,
                       help='Ratio of positive samples (0.0-1.0)')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                       help='Ratio of training vs validation samples')
    parser.add_argument('--frame-interval', type=int, default=30,
                       help='Extract every N frames from video')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not os.path.exists(args.templates_dir):
        raise ValueError(f"Templates directory does not exist: {args.templates_dir}")
    if not os.path.exists(args.video):
        raise ValueError(f"Video file does not exist: {args.video}")
    
    # Create generator
    generator = FootballSyntheticDataGenerator(
        templates_dir=args.templates_dir,
        video_path=args.video,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio
    )
    
    # Generate dataset
    stats = generator.generate_dataset(
        num_samples=args.num_samples,
        positive_ratio=args.positive_ratio,
        frame_interval=args.frame_interval
    )
    
    print(f"\nDataset ready for training!")
    print(f"Use this config in your training:")
    print(f'  "train_data_dir": "{args.output_dir}/train"')
    print(f'  "val_data_dir": "{args.output_dir}/val"')


if __name__ == "__main__":
    main()