import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance, ImageFilter
import os
import json
import numpy as np
import cv2
from typing import Dict, Tuple, List
import random


class FootballAdBannerDataset(Dataset):
    """
    Specialized dataset for football ad banner detection.
    Includes football-specific augmentations and handling.
    """
    
    def __init__(self, 
                 data_dir: str, 
                 image_size: int = 224, 
                 augment: bool = True,
                 football_augmentations: bool = True):
        self.data_dir = data_dir
        self.image_size = image_size
        self.augment = augment
        self.football_augmentations = football_augmentations
        
        # Load annotations
        self.annotations = self._load_annotations()
        
        # Define base transforms
        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Football-specific augmentation parameters
        self.led_board_curve_range = (-15, 15)  # Perspective distortion degrees
        self.motion_blur_range = (0, 3)  # Motion blur kernel size
        self.broadcast_color_range = (0.8, 1.2)  # Broadcast color variation
        
    def _load_annotations(self) -> List[Dict]:
        """Load annotations from JSON file"""
        annotations_path = os.path.join(self.data_dir, 'annotations.json')
        
        if not os.path.exists(annotations_path):
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")
        
        with open(annotations_path, 'r') as f:
            data = json.load(f)
        
        # Filter out non-annotated samples if this is training data
        annotations = data['annotations']
        if self.augment:  # Training mode
            annotations = [ann for ann in annotations if ann.get('annotated', False)]
        
        return annotations
    
    def _apply_football_augmentations(self, image: Image.Image) -> Image.Image:
        """Apply football-specific augmentations"""
        if not self.football_augmentations:
            return image
        
        # Convert to numpy for OpenCV operations
        img_np = np.array(image)
        
        # 1. LED Board Curve Simulation (perspective transform)
        if random.random() < 0.3:
            img_np = self._simulate_led_curve(img_np)
        
        # 2. Motion Blur (camera/subject movement)
        if random.random() < 0.2:
            img_np = self._apply_motion_blur(img_np)
        
        # 3. Broadcast Color Grading
        if random.random() < 0.4:
            img_np = self._apply_broadcast_color(img_np)
        
        # 4. Stadium Lighting Variation
        if random.random() < 0.3:
            img_np = self._apply_stadium_lighting(img_np)
        
        # Convert back to PIL
        return Image.fromarray(img_np)
    
    def _simulate_led_curve(self, img: np.ndarray) -> np.ndarray:
        """Simulate curved LED board perspective"""
        h, w = img.shape[:2]
        
        # Random perspective distortion
        curve_strength = random.uniform(*self.led_board_curve_range)
        
        # Define source and destination points for perspective transform
        src_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        
        # Add curve to top and bottom edges
        offset = int(w * curve_strength / 100)
        dst_points = np.float32([
            [max(0, -offset), 0], 
            [min(w, w + offset), 0],
            [w, h], 
            [0, h]
        ])
        
        # Apply perspective transform
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        curved_img = cv2.warpPerspective(img, matrix, (w, h))
        
        return curved_img
    
    def _apply_motion_blur(self, img: np.ndarray) -> np.ndarray:
        """Apply motion blur to simulate camera/subject movement"""
        kernel_size = random.randint(*self.motion_blur_range)
        if kernel_size == 0:
            return img
        
        # Create motion blur kernel
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        # Apply blur
        blurred = cv2.filter2D(img, -1, kernel)
        return blurred
    
    def _apply_broadcast_color(self, img: np.ndarray) -> np.ndarray:
        """Apply broadcast-style color grading"""
        # Convert to float for processing
        img_float = img.astype(np.float32) / 255.0
        
        # Random color channel adjustments (simulating broadcast settings)
        for channel in range(3):
            factor = random.uniform(*self.broadcast_color_range)
            img_float[:, :, channel] *= factor
        
        # Clip and convert back
        img_float = np.clip(img_float, 0, 1)
        return (img_float * 255).astype(np.uint8)
    
    def _apply_stadium_lighting(self, img: np.ndarray) -> np.ndarray:
        """Simulate stadium lighting variations"""
        # Convert to HSV for better lighting control
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Adjust value (brightness) channel
        brightness_factor = random.uniform(0.7, 1.3)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brightness_factor, 0, 255)
        
        # Add subtle color temperature shift
        temp_shift = random.randint(-10, 10)
        hsv[:, :, 0] = np.clip(hsv[:, :, 0] + temp_shift, 0, 179)
        
        # Convert back to RGB
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Load and convert image to RGB"""
        try:
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            raise ValueError(f"Failed to load image {image_path}: {str(e)}")
    
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample from the dataset"""
        annotation = self.annotations[idx]
        
        # Load template and frame images
        template_path = os.path.join(self.data_dir, 'templates', annotation['template_id'])
        frame_path = os.path.join(self.data_dir, 'frames', annotation['frame_id'])
        
        template_image = self._load_image(template_path)
        frame_image = self._load_image(frame_path)
        
        # Apply football-specific augmentations to frame
        if self.augment:
            frame_image = self._apply_football_augmentations(frame_image)
            
            # Sometimes augment template too (different lighting/angle)
            if random.random() < 0.2:
                template_image = self._apply_football_augmentations(template_image)
        
        # Apply standard augmentations
        if self.augment:
            frame_image = self._apply_standard_augmentations(frame_image)
        
        # Apply transforms
        template_tensor = self.base_transform(template_image)
        frame_tensor = self.base_transform(frame_image)
        
        # Prepare label and bbox
        label = torch.tensor(annotation['label'], dtype=torch.float32)
        bbox = torch.tensor(annotation['bbox'], dtype=torch.float32)
        
        # Ensure bbox is valid
        bbox = torch.clamp(bbox, 0.0, 1.0)
        
        # Additional metadata for football-specific analysis
        metadata = {
            'stadium': annotation.get('stadium', 'unknown'),
            'lighting': annotation.get('lighting', 'unknown'),
            'camera_angle': annotation.get('camera_angle', 'unknown'),
            'visibility': annotation.get('visibility', 'unknown')
        }
        
        return {
            'template_image': template_tensor,
            'frame_image': frame_tensor,
            'label': label,
            'bbox': bbox,
            'template_id': annotation['template_id'],
            'frame_id': annotation['frame_id'],
            'metadata': metadata
        }
    
    def _apply_standard_augmentations(self, image: Image.Image) -> Image.Image:
        """Apply standard image augmentations"""
        # Color jitter
        if random.random() < 0.5:
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Brightness
        if random.random() < 0.5:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Contrast
        if random.random() < 0.5:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Horizontal flip (be careful with text-based banners)
        if random.random() < 0.3:  # Lower probability for football
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Slight rotation
        if random.random() < 0.3:
            angle = random.uniform(-5, 5)
            image = image.rotate(angle, expand=False, fillcolor=(128, 128, 128))
        
        return image
    
    def get_dataset_statistics(self) -> Dict:
        """Get statistics about the dataset"""
        stats = {
            'total_samples': len(self.annotations),
            'positive_samples': sum(1 for ann in self.annotations if ann['label'] == 1),
            'negative_samples': sum(1 for ann in self.annotations if ann['label'] == 0),
            'stadiums': {},
            'lighting_conditions': {},
            'camera_angles': {},
            'visibility_types': {}
        }
        
        # Count metadata distributions
        for ann in self.annotations:
            stadium = ann.get('stadium', 'unknown')
            lighting = ann.get('lighting', 'unknown')
            camera = ann.get('camera_angle', 'unknown')
            visibility = ann.get('visibility', 'unknown')
            
            stats['stadiums'][stadium] = stats['stadiums'].get(stadium, 0) + 1
            stats['lighting_conditions'][lighting] = stats['lighting_conditions'].get(lighting, 0) + 1
            stats['camera_angles'][camera] = stats['camera_angles'].get(camera, 0) + 1
            stats['visibility_types'][visibility] = stats['visibility_types'].get(visibility, 0) + 1
        
        stats['positive_ratio'] = stats['positive_samples'] / stats['total_samples']
        
        return stats


if __name__ == "__main__":
    # Test the football dataset
    print("Testing FootballAdBannerDataset...")
    
    try:
        # This will fail without actual data, but shows the interface
        dataset = FootballAdBannerDataset(
            data_dir="football_data/train",
            image_size=224,
            augment=True,
            football_augmentations=True
        )
        
        print(f"Dataset created with {len(dataset)} samples")
        
        # Get statistics
        stats = dataset.get_dataset_statistics()
        print(f"Dataset statistics:")
        print(f"  Total samples: {stats['total_samples']}")
        print(f"  Positive ratio: {stats['positive_ratio']:.2f}")
        print(f"  Stadiums: {list(stats['stadiums'].keys())}")
        print(f"  Lighting: {list(stats['lighting_conditions'].keys())}")
        
    except FileNotFoundError:
        print("No football data found - this is expected for testing")
        print("Use football_data_collector.py to collect actual data")
    
    print("FootballAdBannerDataset implementation complete!")