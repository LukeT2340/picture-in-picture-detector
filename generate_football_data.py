#!/usr/bin/env python3
"""
Synthetic Football Ad Banner Training Data Generator

This script generates training data by placing ad banner templates onto football video frames.
It creates realistic synthetic data for training the ad banner detection model.
"""

import os
import sys
import cv2
import numpy as np
import json
import argparse
from PIL import Image, ImageEnhance, ImageFilter
from typing import List, Tuple, Dict
import random
from pathlib import Path

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


class FootballAdSynthesizer:
    """Generates synthetic training data for football ad banner detection"""
    
    def __init__(self, 
                 templates_dir: str,
                 video_path: str,
                 output_dir: str,
                 frames_per_template: int = 100,
                 positive_ratio: float = 0.7):
        """
        Initialize the synthesizer
        
        Args:
            templates_dir: Directory containing ad banner templates
            video_path: Path to football video file
            output_dir: Directory to save synthetic dataset
            frames_per_template: Number of frames to generate per template
            positive_ratio: Ratio of positive samples (with banners)
        """
        self.templates_dir = Path(templates_dir)
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.frames_per_template = frames_per_template
        self.positive_ratio = positive_ratio
        
        # Create output directories
        self.setup_output_dirs()
        
        # Load templates
        self.templates = self.load_templates()
        if not self.templates:
            raise ValueError(f"No templates found in {templates_dir}")
        
        print(f"Loaded {len(self.templates)} templates")
    
    def setup_output_dirs(self):
        """Create output directory structure"""
        dirs = [
            self.output_dir / "train" / "templates",
            self.output_dir / "train" / "frames", 
            self.output_dir / "val" / "templates",
            self.output_dir / "val" / "frames"
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_templates(self) -> List[Dict]:
        """Load all template images"""
        templates = []
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for file_path in self.templates_dir.iterdir():
            if file_path.suffix.lower() in extensions:
                try:
                    template_img = cv2.imread(str(file_path))
                    if template_img is not None:
                        templates.append({
                            'name': file_path.name,
                            'path': str(file_path),
                            'image': template_img,
                            'height': template_img.shape[0],
                            'width': template_img.shape[1]
                        })
                except Exception as e:
                    print(f"Error loading template {file_path}: {e}")
        
        return templates
    
    def extract_video_frames(self, num_frames: int = 1000) -> List[np.ndarray]:
        """Extract random frames from video"""
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video has {total_frames} total frames")
        
        # Select random frame indices
        frame_indices = sorted(random.sample(range(total_frames), min(num_frames, total_frames)))
        
        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
            
            if len(frames) % 100 == 0:
                print(f"Extracted {len(frames)} frames...")
        
        cap.release()
        print(f"Extracted {len(frames)} frames from video")
        return frames
    
    def get_football_placement_regions(self, frame_shape: Tuple[int, int]) -> List[Dict]:
        """
        Define realistic placement regions for ad banners in football scenes
        
        Returns list of regions with their properties
        """
        height, width = frame_shape
        
        regions = [
            # Perimeter LED boards (sides)
            {
                'name': 'left_perimeter',
                'bbox': [0.0, 0.3, 0.15, 0.4],  # Left side of field
                'scale_range': (0.05, 0.15),
                'rotation_range': (-5, 5),
                'perspective': True
            },
            {
                'name': 'right_perimeter', 
                'bbox': [0.85, 0.3, 0.15, 0.4],  # Right side of field
                'scale_range': (0.05, 0.15),
                'rotation_range': (-5, 5),
                'perspective': True
            },
            # Top perimeter (far side)
            {
                'name': 'top_perimeter',
                'bbox': [0.2, 0.1, 0.6, 0.2],  # Top of field (far from camera)
                'scale_range': (0.03, 0.08),
                'rotation_range': (-2, 2),
                'perspective': True
            },
            # Bottom perimeter (near side)
            {
                'name': 'bottom_perimeter',
                'bbox': [0.1, 0.7, 0.8, 0.25],  # Bottom of field (near camera)
                'scale_range': (0.1, 0.25),
                'rotation_range': (-3, 3),
                'perspective': False
            },
            # Goal area signage
            {
                'name': 'goal_area',
                'bbox': [0.35, 0.4, 0.3, 0.3],  # Goal/penalty area
                'scale_range': (0.08, 0.18),
                'rotation_range': (-8, 8),
                'perspective': True
            },
            # Corner areas
            {
                'name': 'corner_left',
                'bbox': [0.0, 0.6, 0.2, 0.3],  # Left corner
                'scale_range': (0.06, 0.12),
                'rotation_range': (-15, 15),
                'perspective': True
            },
            {
                'name': 'corner_right',
                'bbox': [0.8, 0.6, 0.2, 0.3],  # Right corner
                'scale_range': (0.06, 0.12),
                'rotation_range': (-15, 15),
                'perspective': True
            }
        ]
        
        return regions
    
    def apply_realistic_transformations(self, template: np.ndarray, region: Dict) -> Tuple[np.ndarray, float]:
        """Apply realistic transformations to template based on placement region"""
        
        # Convert to PIL for easier transformations
        template_pil = Image.fromarray(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
        
        # Random scaling within region constraints
        scale = random.uniform(*region['scale_range'])
        
        # Calculate new size
        orig_w, orig_h = template_pil.size
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        # Resize
        template_pil = template_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Random rotation
        rotation = random.uniform(*region['rotation_range'])
        if abs(rotation) > 0.5:
            template_pil = template_pil.rotate(rotation, expand=True, fillcolor=(0, 0, 0))
        
        # Apply perspective transformation for certain regions
        if region.get('perspective', False) and random.random() < 0.3:
            template_pil = self.apply_perspective_transform(template_pil)
        
        # Lighting/color adjustments
        template_pil = self.apply_lighting_effects(template_pil, region['name'])
        
        # Add slight blur for distance effect
        if 'top' in region['name'] or scale < 0.1:
            template_pil = template_pil.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Convert back to OpenCV format
        template_transformed = cv2.cvtColor(np.array(template_pil), cv2.COLOR_RGB2BGR)
        
        return template_transformed, scale
    
    def apply_perspective_transform(self, image: Image.Image) -> Image.Image:
        """Apply subtle perspective transformation"""
        width, height = image.size
        
        # Define perspective coefficients (subtle transformation)
        coeffs = [
            1 + random.uniform(-0.1, 0.1),  # x scale
            random.uniform(-0.05, 0.05),    # x skew
            random.uniform(-5, 5),          # x translation
            random.uniform(-0.05, 0.05),    # y skew  
            1 + random.uniform(-0.1, 0.1),  # y scale
            random.uniform(-5, 5),          # y translation
            random.uniform(-0.0001, 0.0001), # perspective x
            random.uniform(-0.0001, 0.0001)  # perspective y
        ]
        
        return image.transform(image.size, Image.Transform.PERSPECTIVE, coeffs)
    
    def apply_lighting_effects(self, image: Image.Image, region_name: str) -> Image.Image:
        """Apply realistic lighting effects based on region"""
        
        # Brightness adjustments based on typical stadium lighting
        if 'top' in region_name:
            # Far areas might be slightly darker
            brightness = random.uniform(0.8, 1.0)
        else:
            # Near areas typically well lit
            brightness = random.uniform(0.9, 1.1)
        
        # Contrast variations
        contrast = random.uniform(0.9, 1.1)
        
        # Saturation (LED boards might be more saturated)
        if 'perimeter' in region_name:
            saturation = random.uniform(1.0, 1.2)
        else:
            saturation = random.uniform(0.9, 1.1)
        
        # Apply enhancements
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast)
            
        if saturation != 1.0:
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(saturation)
        
        return image
    
    def place_template_on_frame(self, frame: np.ndarray, template: Dict, region: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Place template on frame in specified region"""
        
        frame_h, frame_w = frame.shape[:2]
        
        # Apply transformations
        transformed_template, scale = self.apply_realistic_transformations(template['image'], region)
        temp_h, temp_w = transformed_template.shape[:2]
        
        # Calculate placement position within region
        region_bbox = region['bbox']  # [x, y, w, h] normalized
        
        region_x = int(region_bbox[0] * frame_w)
        region_y = int(region_bbox[1] * frame_h)
        region_w = int(region_bbox[2] * frame_w)
        region_h = int(region_bbox[3] * frame_h)
        
        # Random position within region
        max_x = max(0, region_w - temp_w)
        max_y = max(0, region_h - temp_h)
        
        if max_x <= 0 or max_y <= 0:
            # Template too large for region, place at region start
            x = region_x
            y = region_y
            # Resize template to fit
            temp_w = min(temp_w, region_w)
            temp_h = min(temp_h, region_h)
            transformed_template = cv2.resize(transformed_template, (temp_w, temp_h))
        else:
            x = region_x + random.randint(0, max_x)
            y = region_y + random.randint(0, max_y)
        
        # Ensure placement is within frame bounds
        x = max(0, min(x, frame_w - temp_w))
        y = max(0, min(y, frame_h - temp_h))
        temp_w = min(temp_w, frame_w - x)
        temp_h = min(temp_h, frame_h - y)
        
        # Create result frame
        result_frame = frame.copy()
        
        # Blend template onto frame with alpha blending for realism
        alpha = random.uniform(0.8, 1.0)  # Slight transparency
        
        roi = result_frame[y:y+temp_h, x:x+temp_w]
        template_region = transformed_template[:temp_h, :temp_w]
        
        # Apply alpha blending
        blended = cv2.addWeighted(roi, 1-alpha, template_region, alpha, 0)
        result_frame[y:y+temp_h, x:x+temp_w] = blended
        
        # Calculate normalized bounding box
        bbox = np.array([
            x / frame_w,           # x normalized
            y / frame_h,           # y normalized  
            temp_w / frame_w,      # width normalized
            temp_h / frame_h       # height normalized
        ])
        
        return result_frame, bbox
    
    def generate_synthetic_sample(self, frame: np.ndarray, template: Dict, sample_id: int, split: str = 'train') -> Dict:
        """Generate a single synthetic training sample"""
        
        # Decide if this is positive or negative sample
        is_positive = random.random() < self.positive_ratio
        
        if is_positive:
            # Select random region for placement
            regions = self.get_football_placement_regions(frame.shape[:2])
            region = random.choice(regions)
            
            # Place template on frame
            result_frame, bbox = self.place_template_on_frame(frame, template, region)
            label = 1
        else:
            # Negative sample (no banner)
            result_frame = frame.copy()
            bbox = np.array([0.0, 0.0, 0.0, 0.0])
            label = 0
        
        # Save frame
        frame_filename = f"{template['name'][:-4]}_{sample_id:04d}.jpg"
        frame_path = self.output_dir / split / "frames" / frame_filename
        cv2.imwrite(str(frame_path), result_frame)
        
        # Copy template to output
        template_filename = template['name']
        template_output_path = self.output_dir / split / "templates" / template_filename
        if not template_output_path.exists():
            cv2.imwrite(str(template_output_path), template['image'])
        
        # Create annotation
        annotation = {
            'template_id': template_filename,
            'frame_id': frame_filename,
            'label': label,
            'bbox': bbox.tolist(),
            'region': region['name'] if is_positive else 'none'
        }
        
        return annotation
    
    def generate_dataset(self):
        """Generate complete synthetic dataset"""
        print("Starting synthetic dataset generation...")
        
        # Extract frames from video
        total_samples_needed = len(self.templates) * self.frames_per_template
        frames = self.extract_video_frames(num_frames=total_samples_needed * 2)  # Extract more frames than needed
        
        if len(frames) < total_samples_needed:
            print(f"Warning: Only extracted {len(frames)} frames, but need {total_samples_needed}")
        
        # Generate samples for each template
        all_annotations = {'train': [], 'val': []}
        
        for template_idx, template in enumerate(self.templates):
            print(f"Processing template {template_idx + 1}/{len(self.templates)}: {template['name']}")
            
            template_annotations = []
            
            for sample_idx in range(self.frames_per_template):
                # Select random frame
                frame = random.choice(frames)
                
                # Determine split (80% train, 20% val)
                split = 'train' if random.random() < 0.8 else 'val'
                
                # Generate sample
                annotation = self.generate_synthetic_sample(frame, template, sample_idx, split)
                template_annotations.append(annotation)
                all_annotations[split].append(annotation)
                
                if (sample_idx + 1) % 25 == 0:
                    print(f"  Generated {sample_idx + 1}/{self.frames_per_template} samples")
        
        # Save annotations
        for split in ['train', 'val']:
            annotations_path = self.output_dir / split / 'annotations.json'
            with open(annotations_path, 'w') as f:
                json.dump({'annotations': all_annotations[split]}, f, indent=2)
            
            print(f"Saved {len(all_annotations[split])} {split} annotations to {annotations_path}")
        
        # Print summary
        total_samples = sum(len(all_annotations[split]) for split in ['train', 'val'])
        positive_samples = sum(1 for split in ['train', 'val'] for ann in all_annotations[split] if ann['label'] == 1)
        
        print(f"\nDataset generation complete!")
        print(f"Total samples: {total_samples}")
        print(f"Positive samples: {positive_samples} ({positive_samples/total_samples*100:.1f}%)")
        print(f"Training samples: {len(all_annotations['train'])}")
        print(f"Validation samples: {len(all_annotations['val'])}")
        print(f"Output directory: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic football ad banner training data')
    parser.add_argument('--templates', type=str, required=True,
                        help='Directory containing ad banner templates')
    parser.add_argument('--video', type=str, required=True,
                        help='Path to football video file')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for synthetic dataset')
    parser.add_argument('--frames-per-template', type=int, default=100,
                        help='Number of frames to generate per template (default: 100)')
    parser.add_argument('--positive-ratio', type=float, default=0.7,
                        help='Ratio of positive samples (default: 0.7)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Validate inputs
    if not os.path.exists(args.templates):
        print(f"Error: Templates directory not found: {args.templates}")
        return 1
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return 1
    
    # Create synthesizer
    try:
        synthesizer = FootballAdSynthesizer(
            templates_dir=args.templates,
            video_path=args.video,
            output_dir=args.output,
            frames_per_template=args.frames_per_template,
            positive_ratio=args.positive_ratio
        )
        
        # Generate dataset
        synthesizer.generate_dataset()
        
        print("\n✅ Synthetic dataset generation completed successfully!")
        print(f"📁 Dataset saved to: {args.output}")
        print("\n🚀 Next steps:")
        print(f"1. Review the generated data in {args.output}")
        print("2. Update your training config to point to this dataset")
        print("3. Start training: python scripts/train.py --config your_config.json")
        
        return 0
        
    except Exception as e:
        print(f"Error generating dataset: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)