# Quick Start Guide

Get the privacy tracking system running in 5 minutes.

## Prerequisites
- Python 3.9 or higher
- pip package manager
- A video file for testing (or use webcam)

## Installation (2 minutes)

### Step 1: Set up virtual environment (Mac/Linux)

```bash
# Clone the repo
git clone https://github.com/yourusername/privacy-tracker.git
cd privacy-tracker

# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# You should see (venv) in your terminal prompt now
```

### Step 2: Install dependencies

```bash
# Install dependencies (inside the activated venv)
pip install -r requirements.txt

# Verify installation
python test_system.py
```

You should see:
```
🎉 ALL TESTS PASSED - System ready for video processing!
```

## Get Test Video (1 minute)

Option 1 - Use your own video:
```bash
# Put any .mp4 video in the data/ folder
cp /path/to/your/video.mp4 data/test.mp4
```

Option 2 - Download a sample (requires YouTube):
```bash
# Install yt-dlp
pip install yt-dlp

# Download a public domain video
yt-dlp -f "best[height<=720]" -o "data/sample.mp4" \
  "https://www.youtube.com/watch?v=SAMPLE_VIDEO_ID"
```

Option 3 - Use webcam (live):
```bash
# No file needed - just use the --webcam flag
# See "Run the System" section below
```

## Run the System (1 minute)

**Important**: Make sure your virtual environment is activated first!
```bash
# If you see (venv) in your prompt, you're good to go
# If not, activate it:
source venv/bin/activate
```

Then run:
```bash
# Basic run with video file - display only (default: blur)
python src/main.py --input data/test.mp4

# Use webcam as input
python src/main.py --webcam

# Try different privacy methods
python src/main.py --webcam --privacy-method pixelate    # Pixelated faces
python src/main.py --webcam --privacy-method blackout    # Black boxes (maximum privacy)
python src/main.py --webcam --privacy-method hybrid      # Pixelate + blur (most secure)

# Save output video
python src/main.py --input data/test.mp4 --output output/result.mp4

# Press 'q' to stop early
```

## What You'll See

The video window will show:
- **Green boxes**: Tracked persons with IDs
- **Masked faces**: Privacy masking applied (method depends on your choice)
- **Top-left overlay**: Real-time metrics
  - FPS: Frames per second
  - Persons Tracked: Current count
  - Faces Masked: Current count
  - Total IDs Assigned: Unique persons seen

### Privacy Method Comparison

| Method | Privacy Level | Speed | Visual Impact |
|--------|--------------|-------|---------------|
| **blur** (default) | High | Fast | Gaussian blur, faces unrecognizable |
| **pixelate** | High | Fast | Minecraft-style pixelation |
| **blackout** | Maximum | Fastest | Solid black boxes, complete obscurity |
| **hybrid** | Maximum | Slower | Pixelate + heavy blur, most secure |

**Recommendation**: Use `blackout` for maximum privacy compliance, or `hybrid` if you need absolute certainty that faces cannot be recovered.

## Troubleshooting

**"command not found: python" or "command not found: pip"**
- You need to activate the virtual environment: `source venv/bin/activate`
- Look for `(venv)` at the start of your terminal prompt
- If you haven't created the venv yet, run: `python3 -m venv venv`

**"Could not open video"**
- Check file path is correct
- Try absolute path: `python src/main.py --input /full/path/to/video.mp4`

**Low FPS (<10)**
- Your CPU might be slow - try: `--model yolov8n.pt` (already default)
- Or install GPU support (see README.md)

**No faces blurred**
- Haar Cascade works best on frontal faces
- Small faces (<30px) won't be detected
- Try a video with clear frontal faces

**"Module not found"**
- Make sure you're in the privacy-tracker directory
- Run: `pip install -r requirements.txt` again

## Next Steps

1. **Customize settings**:
   ```bash
   # Higher quality detection (slower)
   python src/main.py --input data/test.mp4 --model yolov8m.pt

   # More aggressive blur
   python src/main.py --input data/test.mp4 --blur 71

   # Lower confidence threshold (more detections)
   python src/main.py --input data/test.mp4 --confidence 0.3
   ```

2. **Review the code**:
   - [src/detector.py](src/detector.py) - Person detection
   - [src/privacy_masker.py](src/privacy_masker.py) - Face blurring
   - [src/tracker.py](src/tracker.py) - Multi-object tracking
   - [src/main.py](src/main.py) - Main pipeline

3. **Prepare for interview**:
   - Read [CONCEPTS.md](CONCEPTS.md) - Key talking points
   - Review [BUILD_LOG.md](BUILD_LOG.md) - Technical decisions
   - Run some demos to show

## Demo Tips for Interview

1. **Show the code structure** - explain modular design
2. **Run live on a video** - demonstrate real-time performance
3. **Explain trade-offs**:
   - "I chose YOLOv8n for speed over accuracy"
   - "Haar Cascades are fast but miss profile faces"
   - "Tracking persists for 1 second through occlusions"
4. **Discuss extensions**:
   - "Could add zone detection for perimeter monitoring"
   - "DeepSORT would improve re-identification"
   - "Multi-camera fusion would need homography transforms"

Good luck with your interview! 🚀
