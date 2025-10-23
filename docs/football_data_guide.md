# Football Ad Banner Detection - Data Collection Guide

## Dataset Requirements for Football Ad Banner Detection

### Template Collection

You'll need high-quality templates of the ad banners you want to detect:

1. **Clean Banner Images**

   - High resolution (at least 300x150 pixels)
   - Clear, unobstructed view of the banner
   - Various angles if the banner appears on curved LED displays
   - Different lighting conditions (day/night games)

2. **Banner Variations**
   - Same ad with different text/content
   - Seasonal variations
   - Different sponsor logos
   - Animated frame captures (if LED displays change)

### Video Frame Collection

#### Positive Samples (Banner Present)

- Frames where the target banner is clearly visible
- Various camera angles (wide shots, close-ups, side views)
- Different game situations (play action, celebrations, timeouts)
- Various lighting conditions (daylight, floodlights, shadows)
- Different weather conditions (clear, rainy, snowy)
- Multiple stadiums with different LED board configurations

#### Negative Samples (Banner Not Present)

- Frames without the target banner
- Frames with different banners/sponsors
- Empty LED boards or different content
- Close-ups of players (no advertising visible)
- Sky shots, crowd shots
- Frames with similar colors but different content

### Recommended Data Distribution

- 60-70% positive samples (banner present)
- 30-40% negative samples (banner absent)
- Minimum 1000 samples per banner type
- 5000+ samples total for robust training

### Data Augmentation Strategy

- Perspective transforms (simulate camera angles)
- Brightness/contrast adjustments (lighting conditions)
- Gaussian blur (camera motion/focus)
- Random crops (partial banner visibility)
- Color jitter (different broadcast settings)

### Annotation Requirements

For each frame:

```json
{
  "template_id": "nike_swoosh_led.jpg",
  "frame_id": "game1_frame_1234.jpg",
  "label": 1, // 1 if banner present, 0 if not
  "bbox": [0.15, 0.75, 0.35, 0.12], // [x, y, width, height] normalized
  "stadium": "wembley",
  "lighting": "floodlight",
  "camera_angle": "wide",
  "visibility": "full" // full, partial, occluded
}
```

### Special Considerations for Football

1. **LED Board Challenges**

   - Curved displays (perspective distortion)
   - Animated content (temporal consistency)
   - Reflection and glare
   - Viewing angle variations

2. **Camera Movement**

   - Pan/tilt/zoom during play
   - Motion blur during fast action
   - Different broadcast camera positions

3. **Occlusion Handling**

   - Players running in front of boards
   - Referee/staff blocking view
   - Partial visibility at frame edges

4. **Scale Variations**
   - Wide shots (small banner in frame)
   - Close-ups (large banner sections)
   - Zoom-in during replays
