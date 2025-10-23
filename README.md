# Ad Banner Detection Neural Network

A PyTorch-based neural network that detects ad banners in video frames by comparing them with template images. The model outputs both a detection confidence score and a bounding box for the detected banner.

## Features

- **Dual Input Architecture**: Takes both ad banner template and video frame as inputs
- **Detection + Localization**: Outputs detection confidence and bounding box coordinates
- **ResNet50 Backbone**: Uses pretrained ResNet50 for robust feature extraction
- **Cross-Attention Mechanism**: Enables effective template-frame matching
- **Comprehensive Training Pipeline**: Includes data loading, augmentation, and evaluation
- **Flexible Inference**: Supports single images, batches, and video processing
- **Synthetic Data Generation**: Built-in capability to generate training data

## Architecture

The model consists of three main components:

1. **Feature Extractor**: Shared ResNet50 backbone for both template and frame images
2. **Similarity Network**: Cross-attention mechanism to compute template-frame similarity
3. **Bounding Box Regressor**: Predicts normalized bounding box coordinates

```
Template Image ─┐
               ├─► Feature Extractor ─► Similarity Net ─► Detection Score
Frame Image ────┤                    └─► Bbox Regressor ─► Bounding Box
               └─► Feature Extractor ────┘
```

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd LoFTR
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

### Option 1: Manual Dataset

Create your dataset with the following structure:

```
data/
├── train/
│   ├── annotations.json
│   ├── templates/
│   │   ├── template_001.jpg
│   │   └── template_002.jpg
│   └── frames/
│       ├── frame_001.jpg
│       └── frame_002.jpg
└── val/
    ├── annotations.json
    ├── templates/
    └── frames/
```

The `annotations.json` file should contain:

```json
{
  "annotations": [
    {
      "template_id": "template_001.jpg",
      "frame_id": "frame_001.jpg",
      "label": 1,
      "bbox": [0.1, 0.2, 0.3, 0.4]
    }
  ]
}
```

Where:

- `label`: 1 if banner is present, 0 if not
- `bbox`: [x, y, width, height] in normalized coordinates [0, 1]

### Option 2: Synthetic Data Generation

Use the built-in synthetic data generator:

```python
from utils.dataset import SyntheticAdBannerDataset

dataset = SyntheticAdBannerDataset(
    templates_dir="path/to/banner/templates",
    backgrounds_dir="path/to/background/images",
    samples_per_epoch=1000,
    positive_ratio=0.7
)
```

## Training

1. Prepare your configuration file (see `configs/train_config.json`)

2. Run training:

```bash
python scripts/train.py --config configs/train_config.json
```

3. Resume from checkpoint (optional):

```bash
python scripts/train.py --config configs/train_config.json --resume checkpoints/latest.pth
```

### Configuration Options

Key configuration parameters:

- `image_size`: Input image size (default: 224)
- `batch_size`: Training batch size
- `learning_rate`: Learning rate for optimizer
- `epochs`: Number of training epochs
- `detection_weight`: Weight for classification loss
- `bbox_weight`: Weight for bounding box regression loss

## Inference

### Single Image Detection

```bash
python scripts/inference.py \
    --model checkpoints/best.pth \
    --template path/to/banner/template.jpg \
    --input path/to/video/frame.jpg \
    --output results/ \
    --threshold 0.5 \
    --visualize
```

### Video Processing

```bash
python scripts/inference.py \
    --model checkpoints/best.pth \
    --template path/to/banner/template.jpg \
    --input path/to/video.mp4 \
    --output results/ \
    --threshold 0.5 \
    --frame-interval 30 \
    --visualize
```

### Python API

```python
from scripts.inference import AdBannerInference

# Initialize detector
detector = AdBannerInference("checkpoints/best.pth")

# Detect in single frame
result = detector.detect_single(
    template_path="template.jpg",
    frame_path="frame.jpg",
    threshold=0.5
)

print(f"Detected: {result['detected']}")
print(f"Score: {result['detection_score']:.3f}")
print(f"Bbox: {result['bbox_pixels']}")
```

## Model Architecture Details

### Feature Extractor

- Based on ResNet50 pretrained on ImageNet
- Removes final classification layers
- Outputs feature maps of shape [B, 2048, 7, 7]

### Similarity Network

- Projects template and frame features to 256-dimensional space
- Uses multi-head attention for cross-modal matching
- Outputs detection confidence score

### Bounding Box Regressor

- Concatenates template and frame features
- Uses fully connected layers to predict normalized bbox coordinates
- Outputs [x, y, width, height] in range [0, 1]

### Loss Function

- **Classification Loss**: Binary cross-entropy with logits
- **Regression Loss**: Smooth L1 loss for bounding box coordinates
- **IoU Loss**: Intersection over Union loss for better localization

## Evaluation Metrics

The model is evaluated using:

- **Detection Metrics**: Accuracy, Precision, Recall, F1-Score, AUC
- **Localization Metrics**: Mean IoU, Accuracy at IoU thresholds (0.5, 0.7, 0.9)

## Tips for Best Results

### Data Collection

- Use diverse template images with different angles and lighting
- Include challenging negative samples
- Ensure balanced dataset (50-70% positive samples)

### Training

- Start with pretrained weights
- Use data augmentation (color jitter, rotation, scaling)
- Monitor both detection and localization metrics
- Use learning rate scheduling

### Inference

- Tune detection threshold based on validation data
- Consider ensemble methods for critical applications
- Post-process results with non-maximum suppression if needed

## File Structure

```
LoFTR/
├── models/
│   └── ad_banner_detector.py    # Main model architecture
├── utils/
│   ├── dataset.py               # Data loading and augmentation
│   ├── losses.py                # Loss functions
│   └── metrics.py               # Evaluation metrics
├── scripts/
│   ├── train.py                 # Training script
│   └── inference.py             # Inference script
├── configs/
│   └── train_config.json        # Training configuration
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## Common Issues and Solutions

### Low Detection Accuracy

- Check data quality and annotations
- Increase training epochs or adjust learning rate
- Try different loss weights
- Add more data augmentation

### Poor Localization (Low IoU)

- Increase bbox_weight in loss function
- Use more precise annotations
- Consider using Focal Loss for hard examples

### Training Instability

- Reduce learning rate
- Add gradient clipping
- Check for corrupted data samples

## Advanced Usage

### Custom Loss Functions

You can implement custom loss functions in `utils/losses.py`:

```python
class CustomLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # Your custom loss implementation

    def forward(self, pred_scores, pred_boxes, gt_labels, gt_boxes):
        # Compute your custom loss
        return loss
```

### Custom Metrics

Add custom evaluation metrics in `utils/metrics.py`:

```python
def custom_metric(pred_scores, pred_boxes, gt_labels, gt_boxes):
    # Your custom metric implementation
    return metric_value
```

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{ad_banner_detection,
  title={Ad Banner Detection Neural Network},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For questions and support, please open an issue on GitHub or contact [your-email@domain.com].
