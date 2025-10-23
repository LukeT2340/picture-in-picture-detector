import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import os
import json
import numpy as np
import cv2
from typing import Dict, Tuple, List


class AdBannerDataset(Dataset):
    """
    Dataset for ad banner detection training.
    
    Expected data structure:
    data_dir/
    ├── annotations.json  # Contains image pairs and annotations
    ├── templates/        # Ad banner template images
    └── frames/          # Video frame images
    
    annotations.json format:
    {
        "annotations": [
            {
                "template_id": "template_001.jpg",
                "frame_id": "frame_001.jpg", 
                "label": 1,  # 1 if banner present, 0 if not
                "bbox": [x, y, width, height]  # normalized coordinates [0, 1]
            },
            ...
        ]
    }
    """
    
    def __init__(self, data_dir: str, image_size: int = 224, augment: bool = True):
        self.data_dir = data_dir
        self.image_size = image_size
        self.augment = augment
        
        # Load annotations
        self.annotations = self._load_annotations()
        
        # Define transforms
        self.transform = self._create_transforms()
        
    def _load_annotations(self) -> List[Dict]:
        """Load annotations from JSON file"""
        annotations_path = os.path.join(self.data_dir, 'annotations.json')
        
        if not os.path.exists(annotations_path):
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")
        
        with open(annotations_path, 'r') as f:
            data = json.load(f)
        
        return data['annotations']
    
    def _create_transforms(self) -> transforms.Compose:
        """Create image transforms"""
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])  # ImageNet normalization
        ]
        
        if self.augment:
            # Add augmentations for training
            augment_list = [
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            ]
            # Insert augmentations before Resize
            transform_list = augment_list + transform_list
        
        return transforms.Compose(transform_list)
    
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
        
        # Apply transforms
        template_tensor = self.transform(template_image)
        frame_tensor = self.transform(frame_image)
        
        # Prepare label and bbox
        label = torch.tensor(annotation['label'], dtype=torch.float32)
        bbox = torch.tensor(annotation['bbox'], dtype=torch.float32)
        
        # Ensure bbox is valid (normalized coordinates)
        bbox = torch.clamp(bbox, 0.0, 1.0)
        
        return {
            'template_image': template_tensor,
            'frame_image': frame_tensor,
            'label': label,
            'bbox': bbox,
            'template_id': annotation['template_id'],
            'frame_id': annotation['frame_id']
        }


class SyntheticAdBannerDataset(Dataset):
    """
    Synthetic dataset generator for ad banner detection.
    This creates training data by placing ad banners randomly in background images.
    """
    
    def __init__(self, 
                 templates_dir: str,
                 backgrounds_dir: str,
                 image_size: int = 224,
                 samples_per_epoch: int = 1000,
                 positive_ratio: float = 0.7):
        
        self.templates_dir = templates_dir
        self.backgrounds_dir = backgrounds_dir
        self.image_size = image_size
        self.samples_per_epoch = samples_per_epoch
        self.positive_ratio = positive_ratio
        
        # Load template and background file lists
        self.template_files = self._get_image_files(templates_dir)
        self.background_files = self._get_image_files(backgrounds_dir)
        
        if not self.template_files:
            raise ValueError(f"No template images found in {templates_dir}")
        if not self.background_files:
            raise ValueError(f"No background images found in {backgrounds_dir}")
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def _get_image_files(self, directory: str) -> List[str]:
        """Get list of image files in directory"""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        files = []
        
        for file in os.listdir(directory):
            if any(file.lower().endswith(ext) for ext in extensions):
                files.append(os.path.join(directory, file))
        
        return files
    
    def _place_template_on_background(self, template: np.ndarray, background: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Place template on background image and return the result with bbox
        
        Returns:
            result_image: Background with template placed
            bbox: [x, y, width, height] in normalized coordinates
        """
        bg_h, bg_w = background.shape[:2]
        temp_h, temp_w = template.shape[:2]
        
        # Random scaling of template (20% to 80% of background size)
        min_scale = 0.2
        max_scale = 0.8
        scale = np.random.uniform(min_scale, max_scale)
        
        new_temp_w = int(temp_w * scale * min(bg_w, bg_h) / max(temp_w, temp_h))
        new_temp_h = int(temp_h * scale * min(bg_w, bg_h) / max(temp_w, temp_h))
        
        # Resize template
        template_resized = cv2.resize(template, (new_temp_w, new_temp_h))
        
        # Random position
        max_x = bg_w - new_temp_w
        max_y = bg_h - new_temp_h
        
        if max_x <= 0 or max_y <= 0:
            # Template too large, place at origin
            x, y = 0, 0
            new_temp_w = min(new_temp_w, bg_w)
            new_temp_h = min(new_temp_h, bg_h)
            template_resized = template_resized[:new_temp_h, :new_temp_w]
        else:
            x = np.random.randint(0, max_x)
            y = np.random.randint(0, max_y)
        
        # Create result image
        result = background.copy()
        
        # Add some transparency/blending for realism
        alpha = np.random.uniform(0.7, 1.0)
        result[y:y+new_temp_h, x:x+new_temp_w] = (
            alpha * template_resized + (1 - alpha) * result[y:y+new_temp_h, x:x+new_temp_w]
        ).astype(np.uint8)
        
        # Calculate normalized bbox
        bbox = np.array([
            x / bg_w,  # x
            y / bg_h,  # y
            new_temp_w / bg_w,  # width
            new_temp_h / bg_h   # height
        ])
        
        return result, bbox
    
    def __len__(self) -> int:
        return self.samples_per_epoch
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate a synthetic sample"""
        # Decide if this is a positive or negative sample
        is_positive = np.random.random() < self.positive_ratio
        
        # Load random template and background
        template_path = np.random.choice(self.template_files)
        background_path = np.random.choice(self.background_files)
        
        template = cv2.imread(template_path)
        background = cv2.imread(background_path)
        
        if template is None or background is None:
            # Fallback to first available images
            template = cv2.imread(self.template_files[0])
            background = cv2.imread(self.background_files[0])
        
        # Convert BGR to RGB
        template = cv2.cvtColor(template, cv2.COLOR_BGR2RGB)
        background = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)
        
        if is_positive:
            # Create positive sample by placing template on background
            frame_image, bbox = self._place_template_on_background(template, background)
            label = 1.0
        else:
            # Create negative sample (just background)
            frame_image = background
            bbox = np.array([0.0, 0.0, 0.0, 0.0])  # No bbox for negative samples
            label = 0.0
        
        # Convert to PIL Images for transforms
        template_pil = Image.fromarray(template)
        frame_pil = Image.fromarray(frame_image)
        
        # Apply transforms
        template_tensor = self.transform(template_pil)
        frame_tensor = self.transform(frame_pil)
        
        return {
            'template_image': template_tensor,
            'frame_image': frame_tensor,
            'label': torch.tensor(label, dtype=torch.float32),
            'bbox': torch.tensor(bbox, dtype=torch.float32),
            'template_id': os.path.basename(template_path),
            'frame_id': os.path.basename(background_path)
        }


def create_sample_annotations(data_dir: str, num_samples: int = 100):
    """
    Create sample annotations file for testing
    """
    os.makedirs(os.path.join(data_dir, 'templates'), exist_ok=True)
    os.makedirs(os.path.join(data_dir, 'frames'), exist_ok=True)
    
    annotations = []
    
    for i in range(num_samples):
        # Generate random annotation
        annotation = {
            'template_id': f'template_{i:03d}.jpg',
            'frame_id': f'frame_{i:03d}.jpg',
            'label': np.random.randint(0, 2),  # Random 0 or 1
            'bbox': [
                np.random.uniform(0, 0.5),  # x
                np.random.uniform(0, 0.5),  # y
                np.random.uniform(0.1, 0.3),  # width
                np.random.uniform(0.1, 0.3)   # height
            ]
        }
        annotations.append(annotation)
    
    # Save annotations
    data = {'annotations': annotations}
    annotations_path = os.path.join(data_dir, 'annotations.json')
    
    with open(annotations_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Sample annotations created at {annotations_path}")
    return annotations_path


if __name__ == "__main__":
    # Test the dataset
    print("Testing AdBannerDataset...")
    
    # Create sample data directory and annotations
    data_dir = "sample_data"
    create_sample_annotations(data_dir)
    
    # Test dataset (this will fail without actual images, but shows the structure)
    try:
        dataset = AdBannerDataset(data_dir, image_size=224, augment=True)
        print(f"Dataset created with {len(dataset)} samples")
        
        # Try to get first sample (will fail without images)
        sample = dataset[0]
        print("Sample keys:", list(sample.keys()))
        
    except Exception as e:
        print(f"Expected error (no actual images): {e}")
    
    print("Dataset implementation complete!")