# Football Ad Banner Synthetic Data Generator

## Overview

This script generates synthetic training data for football ad banner detection by intelligently placing ad banner templates onto football video frames. It creates realistic training data with proper football field placement regions, lighting effects, and transformations.

## Features

- **Realistic Placement**: Places banners in authentic football locations (perimeter LED boards, goal areas, corner flags)
- **Smart Transformations**: Applies perspective, lighting, blur, and scaling based on field position
- **Diverse Augmentation**: Rotation, brightness, contrast, and saturation variations
- **Balanced Dataset**: Configurable positive/negative sample ratio
- **Football-Specific Regions**: 7 different placement zones with appropriate characteristics

## Usage

### Basic Usage

```bash
python generate_football_data.py \
    --templates path/to/ad/templates/ \
    --video path/to/football/game.mp4 \
    --output path/to/output/dataset/
```

### Advanced Usage

```bash
python generate_football_data.py \
    --templates ad_banners/ \
    --video premier_league_game.mp4 \
    --output football_dataset/ \
    --frames-per-template 200 \
    --positive-ratio 0.75 \
    --seed 42
```

### Parameters

- `--templates`: Directory containing ad banner template images (JPG/PNG)
- `--video`: Path to football video file (MP4/AVI/MOV)
- `--output`: Output directory for generated dataset
- `--frames-per-template`: Number of training samples per template (default: 100)
- `--positive-ratio`: Fraction of samples with banners (default: 0.7)
- `--seed`: Random seed for reproducibility (default: 42)

## Template Requirements

### Ad Banner Templates

Your template directory should contain clean ad banner images:

```
templates/
├── nike_swoosh.jpg
├── pepsi_logo.png
├── mastercard_banner.jpg
├── emirates_airline.png
└── adidas_stripes.jpg
```

**Template Guidelines:**

- **Resolution**: At least 300x150 pixels
- **Format**: JPG, PNG, BMP supported
- **Content**: Clean, unobstructed banner view
- **Background**: Preferably transparent or solid color
- **Quality**: High contrast, clear text/logos

## Placement Regions

The generator uses 7 realistic football placement regions:

1. **Left Perimeter** (0-15% width, 30-70% height)

   - Side LED boards
   - Small scale (5-15%)
   - Perspective transformation

2. **Right Perimeter** (85-100% width, 30-70% height)

   - Side LED boards
   - Small scale (5-15%)
   - Perspective transformation

3. **Top Perimeter** (20-80% width, 10-30% height)

   - Far side boards
   - Very small scale (3-8%)
   - Distance blur effect

4. **Bottom Perimeter** (10-90% width, 70-95% height)

   - Near side boards
   - Large scale (10-25%)
   - High visibility

5. **Goal Area** (35-65% width, 40-70% height)

   - Goal/penalty area signage
   - Medium scale (8-18%)
   - Variable rotation

6. **Corner Left** (0-20% width, 60-90% height)

   - Corner flag area
   - Medium scale (6-12%)
   - High rotation variance

7. **Corner Right** (80-100% width, 60-90% height)
   - Corner flag area
   - Medium scale (6-12%)
   - High rotation variance

## Transformations Applied

### Scale-Based Effects

- **Distance**: Far regions get smaller scale + blur
- **Proximity**: Near regions get larger scale + sharp details
- **Perspective**: Automatic perspective correction for angled placements

### Lighting Effects

- **Perimeter LED**: Enhanced saturation (LED effect)
- **Far Areas**: Slightly reduced brightness
- **Near Areas**: Full brightness
- **Random Variations**: ±10% brightness/contrast

### Geometric Transformations

- **Rotation**: Region-appropriate rotation limits
- **Perspective**: Subtle 3D perspective for realism
- **Alpha Blending**: 80-100% opacity for natural integration

## Output Structure

```
output_directory/
├── train/
│   ├── templates/
│   │   ├── nike_swoosh.jpg
│   │   └── pepsi_logo.png
│   ├── frames/
│   │   ├── nike_swoosh_0001.jpg
│   │   ├── nike_swoosh_0002.jpg
│   │   └── pepsi_logo_0001.jpg
│   └── annotations.json
└── val/
    ├── templates/
    ├── frames/
    └── annotations.json
```

### Annotations Format

```json
{
  "annotations": [
    {
      "template_id": "nike_swoosh.jpg",
      "frame_id": "nike_swoosh_0001.jpg",
      "label": 1,
      "bbox": [0.15, 0.35, 0.12, 0.08],
      "region": "left_perimeter"
    }
  ]
}
```

- `label`: 1 for positive (banner present), 0 for negative
- `bbox`: [x, y, width, height] in normalized coordinates [0,1]
- `region`: Placement region name

## Example Workflow

### 1. Prepare Your Data

```bash
# Create template directory
mkdir my_ad_templates/

# Add your ad banner images
cp sponsor_logos/*.jpg my_ad_templates/
```

### 2. Run Generation

```bash
# Generate dataset
python generate_football_data.py \
    --templates my_ad_templates/ \
    --video champions_league_final.mp4 \
    --output champions_dataset/ \
    --frames-per-template 150
```

### 3. Verify Output

```bash
# Check generated data
ls champions_dataset/train/frames/ | wc -l  # Count training frames
head champions_dataset/train/annotations.json  # Check annotations
```

### 4. Update Training Config

```json
{
  "data": {
    "train_data_dir": "champions_dataset/train",
    "val_data_dir": "champions_dataset/val",
    "image_size": 224
  }
}
```

### 5. Start Training

```bash
python scripts/train.py --config football_config.json
```

## Tips for Best Results

### Video Selection

- **High Quality**: 1080p or higher resolution
- **Stable Camera**: Avoid excessive camera movement
- **Clear Field View**: Full field visibility preferred
- **Good Lighting**: Avoid very dark or overexposed footage
- **Duration**: Longer videos provide more frame variety

### Template Quality

- **High Contrast**: Clear text/logos on solid backgrounds
- **Multiple Angles**: Include various viewing angles if available
- **Size Variety**: Mix of large and small banners
- **Clean Backgrounds**: Remove existing backgrounds if possible

### Dataset Balance

- **Positive Ratio**: 60-80% works well for most cases
- **Template Coverage**: Ensure each template gets adequate samples
- **Region Diversity**: Check that all regions are represented

### Performance Optimization

- **Batch Processing**: Process multiple videos in parallel
- **Frame Sampling**: Use `--frames-per-template` to control dataset size
- **Memory Management**: Large videos may require frame chunking

## Troubleshooting

### Common Issues

**"No templates found"**

```bash
# Check template directory exists and contains images
ls -la my_templates/
# Ensure file extensions are supported (.jpg, .png, .bmp)
```

**"Cannot open video"**

```bash
# Verify video file path and format
ffmpeg -i your_video.mp4  # Check video info
# Try converting to MP4 if needed
ffmpeg -i input.mov -c copy output.mp4
```

**"Low frame extraction"**

```bash
# Video might be corrupted or very short
# Check video duration and integrity
ffprobe your_video.mp4
```

**Memory errors**

```bash
# Reduce frames per template or video resolution
python generate_football_data.py ... --frames-per-template 50
```

### Quality Checks

```bash
# Verify balanced dataset
python -c "
import json
with open('dataset/train/annotations.json') as f:
    data = json.load(f)
positive = sum(1 for x in data['annotations'] if x['label'] == 1)
total = len(data['annotations'])
print(f'Positive ratio: {positive/total:.2f}')
"

# Check region distribution
python -c "
import json
from collections import Counter
with open('dataset/train/annotations.json') as f:
    data = json.load(f)
regions = [x['region'] for x in data['annotations'] if x['label'] == 1]
print(Counter(regions))
"
```

## Integration with Training

After generating synthetic data, update your training configuration:

```json
{
  "project_name": "football_ad_detection",
  "data": {
    "train_data_dir": "football_dataset/train",
    "val_data_dir": "football_dataset/val",
    "image_size": 224,
    "num_workers": 4
  },
  "training": {
    "epochs": 50,
    "batch_size": 16,
    "learning_rate": 0.001
  }
}
```

Then train your model:

```bash
python scripts/train.py --config football_config.json
```

The synthetic data will provide a strong foundation for your ad banner detection model, especially when combined with real annotated data if available.
