# Football Ad Banner Detection - Complete Implementation Guide

## 🎯 Recommended Data Strategy for Football Games

### 1. **Data Sources & Collection**

#### A. Video Sources

- **Live Broadcast Feeds**: ESPN, Sky Sports, BT Sport recordings
- **Stadium Security Cameras**: Fixed angle views of LED boards
- **Mobile Phone Recordings**: Fan perspectives (different angles)
- **Official Match Highlights**: High quality, multiple camera angles
- **Training Ground Footage**: Controlled environment for initial testing

#### B. Template Collection Strategy

```
templates/
├── nike/
│   ├── nike_swoosh_white.jpg      # Clean logo on white background
│   ├── nike_swoosh_black.jpg      # Logo on black background
│   ├── nike_just_do_it.jpg        # Text-based banner
│   └── nike_led_animated_01.jpg   # Frame from LED animation
├── adidas/
│   ├── adidas_stripes.jpg
│   └── adidas_impossible_is_nothing.jpg
└── emirates/
    ├── emirates_logo.jpg
    └── emirates_fly_better.jpg
```

### 2. **Specific Challenges in Football**

#### LED Board Characteristics

- **Curved displays**: Modern stadiums use curved LED boards that require perspective handling
- **Animated content**: Banners change every 10-30 seconds
- **Brightness variations**: Auto-adjustment based on ambient light
- **Viewing angles**: Same banner looks different from various camera positions

#### Environmental Factors

- **Player occlusion**: Players running in front of boards (30-40% of frames)
- **Weather effects**: Rain drops on camera, fog, snow
- **Camera movement**: Pan/tilt/zoom following the action
- **Lighting changes**: Day/night transitions, floodlight shadows

### 3. **Data Collection Workflow**

#### Step 1: Video Acquisition

```bash
# Extract frames from match videos
python scripts/football_data_collector.py \
    --video "premier_league_2024_arsenal_vs_chelsea.mp4" \
    --stadium "emirates" \
    --lighting "floodlight" \
    --frame-interval 60 \
    --max-frames 2000
```

#### Step 2: Template Preparation

- Collect high-res sponsor logos (300x150px minimum)
- Include multiple variations (day/night versions)
- Capture different animation frames for LED displays
- Include both positive templates (targets) and negative templates (distractors)

#### Step 3: Manual Annotation

Use tools like LabelImg or CVAT for bounding box annotation:

```json
{
  "template_id": "nike_swoosh.jpg",
  "frame_id": "arsenal_chelsea_frame_001234.jpg",
  "label": 1,
  "bbox": [0.15, 0.75, 0.35, 0.12], // LED board position
  "stadium": "emirates",
  "lighting": "floodlight",
  "camera_angle": "wide",
  "visibility": "full", // full/partial/occluded
  "player_occlusion": false,
  "led_animation_phase": "static" // static/transition/animated
}
```

### 4. **Recommended Dataset Composition**

#### Dataset Size

- **Minimum**: 5,000 annotated frame-template pairs
- **Recommended**: 15,000+ pairs for production use
- **Per banner type**: 1,000+ positive examples

#### Data Distribution

```
Positive samples (banner present): 60-70%
├── Full visibility: 40%
├── Partial visibility: 20%
└── Occluded by players: 10%

Negative samples (banner absent): 30-40%
├── Different banners: 20%
├── Empty LED boards: 10%
└── Non-advertising content: 10%
```

#### Stadium/Environment Diversity

- **Multiple stadiums**: At least 5 different venues
- **Lighting conditions**: Day games (20%), Night games (60%), Mixed (20%)
- **Weather**: Clear (70%), Overcast (20%), Rain/Snow (10%)
- **Camera angles**: Wide shots (50%), Medium (30%), Close-up (20%)

### 5. **Training Strategy**

#### Phase 1: Base Training (Epochs 1-20)

```json
{
  "training": {
    "epochs": 20,
    "batch_size": 16,
    "learning_rate": 0.001,
    "data_augmentation": "standard"
  },
  "loss_weights": {
    "detection": 1.0,
    "bbox": 1.0
  }
}
```

#### Phase 2: Football-Specific Fine-tuning (Epochs 21-50)

```json
{
  "training": {
    "epochs": 30,
    "batch_size": 8,
    "learning_rate": 0.0002,
    "data_augmentation": "football_specific"
  },
  "loss_weights": {
    "detection": 1.0,
    "bbox": 2.0 // Higher weight for precise localization
  },
  "football_augmentations": {
    "led_curve_simulation": true,
    "motion_blur": true,
    "player_occlusion_simulation": true,
    "broadcast_color_grading": true
  }
}
```

### 6. **Model Architecture Recommendations**

#### Backbone Modifications

- Use **ResNet50** or **EfficientNet-B3** as backbone
- Add **attention mechanisms** for LED board focus
- Include **temporal consistency** for video sequences

#### Multi-Scale Detection

```python
# Handle different banner sizes in stadium
scales = [
    (224, 224),  # Standard training size
    (448, 224),  # Wide LED boards
    (112, 112)   # Small corner banners
]
```

### 7. **Evaluation Metrics for Football**

#### Primary Metrics

- **Detection Accuracy**: Overall presence/absence
- **Localization IoU**: Bounding box precision
- **Temporal Consistency**: Same banner across frames

#### Football-Specific Metrics

- **Occlusion Robustness**: Performance when players block view
- **Scale Invariance**: Performance across different camera distances
- **Lighting Adaptation**: Day vs night game performance

### 8. **Production Deployment Considerations**

#### Real-time Processing

- **Frame Rate**: Process every 2-3 seconds (not every frame)
- **Batch Processing**: Queue frames for efficiency
- **GPU Memory**: Optimize for 4GB+ GPU memory

#### Integration with Broadcast Systems

```python
# Example integration
class FootballAdDetector:
    def process_broadcast_stream(self, frame, known_banners):
        detections = []
        for banner_template in known_banners:
            result = self.model.detect(banner_template, frame)
            if result['detected'] and result['score'] > 0.7:
                detections.append({
                    'banner': banner_template,
                    'confidence': result['score'],
                    'location': result['bbox'],
                    'timestamp': frame.timestamp
                })
        return detections
```

### 9. **Cost-Effective Data Collection**

#### Budget-Friendly Approach

1. **Start with highlights**: Use YouTube match highlights (free)
2. **Synthetic data**: Generate synthetic LED board placements
3. **Crowd-sourced annotation**: Use platforms like Amazon Mechanical Turk
4. **Active learning**: Start with small dataset, iteratively improve

#### Premium Approach

1. **Professional broadcast feeds**: License from broadcasters
2. **Stadium partnerships**: Direct access to camera feeds
3. **Professional annotation**: Hire specialized annotation services
4. **Multi-language datasets**: Include international leagues

### 10. **Expected Performance Targets**

#### Development Milestones

- **Week 1**: Basic model (60% accuracy on demo data)
- **Week 2**: Real football data (70% accuracy)
- **Week 4**: Production model (85%+ accuracy)
- **Week 8**: Optimized deployment (90%+ accuracy, <100ms inference)

#### Success Criteria

- **Detection Accuracy**: >90% for clear visibility
- **False Positive Rate**: <5% for non-target banners
- **Localization IoU**: >0.7 for detected banners
- **Real-time Performance**: <100ms per frame

This approach will give you a robust ad banner detection system specifically optimized for football environments! 🏈
