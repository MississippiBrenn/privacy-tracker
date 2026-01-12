# Interview Cheat Sheet - Quick Reference

## 30-Second Elevator Pitch
"I built a real-time person tracking system with automatic face blurring for privacy compliance. It uses YOLOv8 for detection, custom IoU + Hungarian tracking, and Haar Cascades for faces. Achieves 25 FPS on CPU, handles 50 people, maintains IDs through occlusions. Demonstrates balancing capability with privacy constraints - critical for Anduril's autonomous systems."

---

## Core Tech Stack (Memorize)
- **Detection**: YOLOv8n (6.2MB, 30ms, 37.3 mAP)
- **Tracking**: Hybrid IoU + Centroid + Hungarian
- **Privacy**: Haar Cascade + Gaussian Blur (51px)
- **Languages**: Python, OpenCV, PyTorch
- **Performance**: 25 FPS CPU, 60+ FPS GPU

---

## Key Numbers
- **750 lines** of code
- **60 minutes** build time
- **25 FPS** on CPU
- **50 people** max tracking
- **1 second** occlusion handling
- **6.2 MB** model size
- **4 modules** (detector, tracker, masker, main)

---

## Trade-offs Made

| Decision | Why | Alternative | Trade-off |
|----------|-----|-------------|-----------|
| YOLOv8n | Speed | YOLOv8l | 3x faster, -5% accuracy |
| Haar Cascade | Speed | MTCNN | 10x faster, misses profiles |
| Hybrid Tracking | Simplicity | DeepSORT | No appearance, faster |
| CPU-first | Accessibility | GPU-only | Lower FPS, more portable |

---

## Demo Commands
```bash
# Basic
python src/main.py --input data/demo.mp4

# With output
python src/main.py -i data/demo.mp4 -o output/result.mp4

# Optimized
python src/main.py -i data/demo.mp4 -m yolov8s.pt -c 0.6

# Test
python3 test_system.py
```

---

## Architecture in 3 Sentences
1. YOLOv8 detects persons, returns bounding boxes
2. Hungarian algorithm assigns IDs by matching IoU + centroid distance
3. Haar Cascade finds faces in person ROIs, Gaussian blur masks them

---

## Top 5 Interview Questions

**Q: "How does tracking work?"**
A: "Build cost matrix using IoU and centroid distance, Hungarian algorithm finds optimal assignment, track disappeared objects for 30 frames"

**Q: "How would you scale to production?"**
A: "Model quantization (INT8), TensorRT compilation, batch processing, frame skipping, deploy on Jetson for edge"

**Q: "What are failure cases?"**
A: "Low light (add CLAHE), crowded scenes (spatial partitioning), profile faces (upgrade to MTCNN), fast motion (higher FPS camera)"

**Q: "Why this architecture?"**
A: "Modular design - can swap detector/tracker independently. YOLO for speed, Haar for minimal overhead, Hungarian for optimal assignment"

**Q: "Privacy guarantees?"**
A: "Gaussian blur irreversible, no face storage, GDPR-compliant, but gait analysis still possible - would need full-body masking for maximum privacy"

---

## Code Locations

**Detection**: [src/detector.py:31](src/detector.py#L31) - `detect()` method
**Tracking**: [src/tracker.py:94](src/tracker.py#L94) - `compute_iou()`
**Assignment**: [src/tracker.py:124](src/tracker.py#L124) - Hungarian algorithm
**Masking**: [src/privacy_masker.py:62](src/privacy_masker.py#L62) - `apply_blur()`
**Pipeline**: [src/main.py:53](src/main.py#L53) - `process_frame()`

---

## If Asked "What Would You Add?"

**1 hour**: Zone detection, webcam support, JSON export
**1 day**: DeepSORT upgrade, trajectory prediction, TensorRT
**1 week**: Multi-camera fusion, anomaly detection, web dashboard

---

## Questions to Ask Them

1. "What's your edge deployment hardware - Jetson or custom?"
2. "How do you balance model accuracy vs latency in autonomous systems?"
3. "What's your approach to validating CV models for safety-critical applications?"
4. "Do you use model fusion or separate models for perception tasks?"
5. "How does Anduril handle privacy compliance in domestic deployments?"

---

## Algorithm Quick Reference

**IoU Formula**: `intersection_area / union_area`
- Range: 0 (no overlap) to 1 (perfect overlap)
- Threshold: 0.3 (tunable)

**Hungarian Algorithm**: O(n³) optimal assignment
- Minimizes total cost across all assignments
- Handles unequal rows/columns (new/disappeared objects)

**Cost Matrix**: `cost = (1 - IoU) + normalized_distance`
- Lower cost = better match
- Combines spatial overlap + position

**Disappeared Tracking**: 30 frames at 30 FPS = 1 second
- Prevents ID reassignment during occlusions
- Deregister after timeout

---

## Performance Breakdown

| Stage | Time (CPU) | Time (GPU) | Bottleneck |
|-------|-----------|-----------|-----------|
| YOLO Detection | 20-30ms | 5-10ms | Yes |
| Face Detection | 3-5ms | 2-3ms | No |
| Tracking Update | <1ms | <1ms | No |
| Gaussian Blur | 1-2ms | <1ms | No |
| Visualization | 1-2ms | <1ms | No |
| **Total** | **25-40ms** | **8-15ms** | Detection |

---

## Failure Modes & Solutions

| Failure | Cause | Solution |
|---------|-------|----------|
| Low FPS | Slow CPU | Use yolov8n, skip frames, lower resolution |
| ID switches | Crowded scene | Lower IoU threshold, add appearance features |
| Missed faces | Profile/small | Upgrade to MTCNN or lower face minSize |
| False positives | Low confidence | Raise threshold to 0.6-0.7 |
| Memory issues | Long video | Process in chunks, clear tracker periodically |

---

## Privacy Compliance

✅ **GDPR Compliant**:
- No face storage
- Irreversible blur
- Minimal data collection

⚠️ **Limitations**:
- Gait analysis possible
- Clothing/accessories visible
- Body shape identifiable

🔒 **For Maximum Privacy**:
- Full-body semantic segmentation
- Only track centroids/trajectories
- Aggregate statistics only

---

## Confidence Boosters

**What You Built**:
✅ Real-time CV system
✅ Production-ready code
✅ Comprehensive tests
✅ Complete documentation

**What You Demonstrated**:
✅ Algorithm knowledge
✅ Trade-off analysis
✅ Performance optimization
✅ Privacy awareness
✅ Production thinking

**What You Can Discuss**:
✅ 5+ tracking algorithms
✅ Model architectures
✅ Deployment strategies
✅ Scaling approaches
✅ Ethical considerations

---

## Last-Minute Checklist

5 minutes before interview:
- [ ] Open privacy-tracker folder
- [ ] Have demo video ready
- [ ] Open src/main.py in editor
- [ ] Open CHEAT_SHEET.md (this file)
- [ ] Run: `python3 test_system.py` (verify working)
- [ ] Deep breath - you got this! 💪

---

## Emergency Reference

**Can't remember algorithm?**
→ "It uses IoU to measure box overlap, combines with distance, Hungarian algorithm finds optimal matching"

**Blank on trade-off?**
→ "Speed vs accuracy - chose faster model with acceptable accuracy loss for real-time use"

**Forgot a detail?**
→ "Let me show you in the code" (open relevant file)

**Nervous?**
→ Focus on what you built: working system in 60 minutes with tests and docs

---

**You built something impressive. Show it proudly! 🚀**
