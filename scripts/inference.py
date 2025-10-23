import torch
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import argparse
import os
import sys
import json
from typing import List, Dict, Tuple

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.ad_banner_detector import create_model


class AdBannerInference:
    """Inference class for ad banner detection"""
    
    def __init__(self, model_path: str, device: str = 'auto', image_size: int = 224):
        self.device = self._get_device(device)
        self.image_size = image_size
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _get_device(self, device: str) -> torch.device:
        """Get torch device"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            return torch.device(device)
    
    def _load_model(self, model_path: str):
        """Load trained model"""
        print(f"Loading model from {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model
        model = create_model(pretrained=False)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully on {self.device}")
        return model
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Load and convert image to RGB"""
        try:
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            raise ValueError(f"Failed to load image {image_path}: {str(e)}")
    
    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for inference"""
        return self.transform(image).unsqueeze(0).to(self.device)
    
    def detect_single(self, 
                     template_path: str, 
                     frame_path: str, 
                     threshold: float = 0.5) -> Dict:
        """
        Detect ad banner in a single frame
        
        Args:
            template_path: Path to template image
            frame_path: Path to frame image
            threshold: Detection threshold
        
        Returns:
            Detection result dictionary
        """
        # Load images
        template_image = self._load_image(template_path)
        frame_image = self._load_image(frame_path)
        
        # Preprocess
        template_tensor = self._preprocess_image(template_image)
        frame_tensor = self._preprocess_image(frame_image)
        
        # Inference
        with torch.no_grad():
            scores, bboxes = self.model(template_tensor, frame_tensor)
            score = torch.sigmoid(scores[0]).item()
            bbox = bboxes[0].cpu().numpy()
        
        # Prepare result
        result = {
            'template_path': template_path,
            'frame_path': frame_path,
            'detection_score': score,
            'detected': score > threshold,
            'bbox_normalized': bbox.tolist(),  # [x, y, width, height] in [0, 1]
            'threshold': threshold
        }
        
        # Convert to pixel coordinates
        frame_width, frame_height = frame_image.size
        bbox_pixels = [
            bbox[0] * frame_width,   # x
            bbox[1] * frame_height,  # y
            bbox[2] * frame_width,   # width
            bbox[3] * frame_height   # height
        ]
        result['bbox_pixels'] = bbox_pixels
        
        return result
    
    def detect_batch(self, 
                    template_paths: List[str], 
                    frame_paths: List[str], 
                    threshold: float = 0.5) -> List[Dict]:
        """
        Detect ad banners in a batch of frames
        
        Args:
            template_paths: List of template image paths
            frame_paths: List of frame image paths
            threshold: Detection threshold
        
        Returns:
            List of detection results
        """
        if len(template_paths) != len(frame_paths):
            raise ValueError("Number of templates and frames must match")
        
        results = []
        
        for template_path, frame_path in zip(template_paths, frame_paths):
            try:
                result = self.detect_single(template_path, frame_path, threshold)
                results.append(result)
            except Exception as e:
                print(f"Error processing {template_path}, {frame_path}: {str(e)}")
                results.append({
                    'template_path': template_path,
                    'frame_path': frame_path,
                    'error': str(e)
                })
        
        return results
    
    def detect_video_frames(self, 
                           template_path: str, 
                           video_path: str, 
                           output_dir: str = None,
                           threshold: float = 0.5,
                           frame_interval: int = 30) -> List[Dict]:
        """
        Detect ad banner in video frames
        
        Args:
            template_path: Path to template image
            video_path: Path to video file
            output_dir: Directory to save detection results
            threshold: Detection threshold
            frame_interval: Process every N frames
        
        Returns:
            List of detection results for each frame
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}, FPS: {fps}")
        print(f"Processing every {frame_interval} frames")
        
        results = []
        frame_count = 0
        
        # Create output directory if specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every frame_interval frames
            if frame_count % frame_interval == 0:
                try:
                    # Convert frame to PIL Image
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_pil = Image.fromarray(frame_rgb)
                    
                    # Save frame temporarily
                    temp_frame_path = f"temp_frame_{frame_count}.jpg"
                    frame_pil.save(temp_frame_path)
                    
                    # Run detection
                    result = self.detect_single(template_path, temp_frame_path, threshold)
                    result['frame_number'] = frame_count
                    result['timestamp'] = frame_count / fps
                    
                    # Save visualization if output directory is specified
                    if output_dir and result['detected']:
                        vis_path = os.path.join(output_dir, f"detection_frame_{frame_count}.jpg")
                        self.visualize_detection(frame_pil, result, vis_path)
                    
                    results.append(result)
                    
                    # Clean up temp file
                    os.remove(temp_frame_path)
                    
                    if result['detected']:
                        print(f"Frame {frame_count}: DETECTED (score: {result['detection_score']:.3f})")
                    
                except Exception as e:
                    print(f"Error processing frame {frame_count}: {str(e)}")
            
            frame_count += 1
        
        cap.release()
        print(f"Processed {len(results)} frames")
        
        return results
    
    def visualize_detection(self, 
                          image: Image.Image, 
                          result: Dict, 
                          output_path: str = None) -> Image.Image:
        """
        Visualize detection result on image
        
        Args:
            image: PIL Image
            result: Detection result dictionary
            output_path: Path to save visualization
        
        Returns:
            PIL Image with visualization
        """
        # Convert to OpenCV format
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        if result['detected']:
            # Get bounding box in pixels
            bbox = result['bbox_pixels']
            x, y, w, h = bbox
            
            # Draw bounding box
            cv2.rectangle(image_cv, 
                         (int(x), int(y)), 
                         (int(x + w), int(y + h)), 
                         (0, 255, 0), 3)
            
            # Add text
            text = f"Score: {result['detection_score']:.3f}"
            cv2.putText(image_cv, text, 
                       (int(x), int(y - 10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Convert back to PIL
        result_image = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        
        # Save if path specified
        if output_path:
            result_image.save(output_path)
            print(f"Visualization saved to {output_path}")
        
        return result_image


def main():
    parser = argparse.ArgumentParser(description='Ad Banner Detection Inference')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--template', type=str, required=True,
                        help='Path to template image')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to frame image or video file')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for results')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Detection threshold')
    parser.add_argument('--frame-interval', type=int, default=30,
                        help='Process every N frames for video input')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--visualize', action='store_true',
                        help='Save visualization images')
    
    args = parser.parse_args()
    
    # Create inference object
    detector = AdBannerInference(args.model, args.device)
    
    # Check if input is video or image
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    is_video = any(args.input.lower().endswith(ext) for ext in video_extensions)
    
    if is_video:
        # Video input
        print("Processing video...")
        results = detector.detect_video_frames(
            args.template, 
            args.input, 
            args.output if args.visualize else None,
            args.threshold, 
            args.frame_interval
        )
        
        # Save results
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            results_path = os.path.join(args.output, 'detection_results.json')
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {results_path}")
        
        # Print summary
        detected_frames = [r for r in results if r.get('detected', False)]
        print(f"\nSummary:")
        print(f"Total frames processed: {len(results)}")
        print(f"Frames with detections: {len(detected_frames)}")
        
        if detected_frames:
            avg_score = np.mean([r['detection_score'] for r in detected_frames])
            print(f"Average detection score: {avg_score:.3f}")
    
    else:
        # Single image input
        print("Processing single frame...")
        result = detector.detect_single(args.template, args.input, args.threshold)
        
        # Print result
        print(f"\nDetection Result:")
        print(f"Detected: {result['detected']}")
        print(f"Score: {result['detection_score']:.4f}")
        print(f"Bounding box (normalized): {result['bbox_normalized']}")
        print(f"Bounding box (pixels): {result['bbox_pixels']}")
        
        # Save visualization
        if args.visualize and args.output:
            os.makedirs(args.output, exist_ok=True)
            frame_image = Image.open(args.input)
            vis_path = os.path.join(args.output, 'detection_visualization.jpg')
            detector.visualize_detection(frame_image, result, vis_path)
        
        # Save result
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            result_path = os.path.join(args.output, 'detection_result.json')
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"Result saved to {result_path}")


if __name__ == "__main__":
    main()