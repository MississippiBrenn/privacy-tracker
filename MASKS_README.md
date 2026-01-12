# Using Fun Masks for Kid-Friendly Privacy

The mask overlay feature allows you to place fun graphics (like animal faces) over detected faces instead of blurring them. This makes the system more kid-friendly and playful!

## Quick Start

```bash
# Use mask overlay with webcam
python src/main.py --webcam --privacy-method mask --mask data/monkey-face.png

# Process video with elephant mask
python src/main.py --input video.mp4 --privacy-method mask --mask data/elephant-face.png
```

## Supported Image Formats

### PNG (Recommended)
- **Fully supported** - No additional dependencies required
- Works with transparency (alpha channel)
- Best performance

### SVG
- **Requires system dependencies** (cairo library)
- On Mac: Install with `brew install cairo pkg-config`
- On Ubuntu/Debian: Install with `sudo apt-get install libcairo2-dev pkg-config`
- Then install Python package: `pip install cairosvg`

## Creating Custom Masks

### Option 1: Use PNG with Transparency
1. Create or find a PNG image with transparent background
2. Recommended size: 400x400 pixels or larger
3. Ensure the image has an alpha channel (transparency)
4. Save to `data/` folder

### Option 2: Convert SVG to PNG
If you have SVG files but can't install cairo:

**Online Converter** (easiest):
- Go to https://cloudconvert.com/svg-to-png
- Upload your SVG file
- Download the PNG
- Save to `data/` folder

**Using Inkscape** (if installed):
```bash
inkscape monkey-face.svg --export-filename=monkey-face.png --export-width=400
```

**Using ImageMagick** (if installed):
```bash
convert -background none monkey-face.svg -resize 400x400 monkey-face.png
```

## Example Masks

The project includes two fun mask options:
- `data/monkey-face.svg` - Monkey face emoji
- `data/elephant-face.svg` - Elephant face emoji

**To use these**: Convert them to PNG first (see instructions above), or install cairo dependencies for direct SVG support.

## How It Works

The mask overlay feature:
1. Detects faces using Haar Cascades
2. Resizes the mask image to match the face size
3. Uses alpha blending to overlay the mask
4. Preserves transparency for natural-looking results

The implementation uses the `apply_mask()` method in [src/privacy_masker.py](src/privacy_masker.py:405-453).

## Troubleshooting

**"Failed to load mask image"**
- If using SVG: Convert to PNG or install cairo (see above)
- Check file path is correct
- Ensure file exists in data/ folder

**Mask looks pixelated**
- Use a higher resolution source image (at least 400x400)
- PNG works better than JPG for masks

**No mask visible**
- Make sure you specified `--privacy-method mask`
- Verify `--mask` path points to valid image file
- Check that faces are being detected (green boxes should appear)
