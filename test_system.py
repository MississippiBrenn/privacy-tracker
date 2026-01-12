"""
Quick test script to verify system is working
Tests each component independently before full integration
"""
import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from detector import PersonDetector
from privacy_masker import PrivacyMasker
from tracker import PersonTracker

def test_detector():
    """Test person detector loads and can make predictions"""
    print("Testing Person Detector...")
    try:
        detector = PersonDetector()
        # Create dummy frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)
        print(f"  ✓ Detector loaded successfully")
        print(f"  ✓ Detections: {len(detections)} (expected 0 for blank frame)")
        return True
    except Exception as e:
        print(f"  ✗ Detector failed: {e}")
        return False

def test_masker():
    """Test privacy masker loads"""
    print("\nTesting Privacy Masker...")
    try:
        masker = PrivacyMasker()
        # Create dummy frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = []  # No detections
        masked_frame, num_faces = masker.mask_persons(frame, detections)
        print(f"  ✓ Masker loaded successfully")
        print(f"  ✓ Faces masked: {num_faces} (expected 0 for blank frame)")
        return True
    except Exception as e:
        print(f"  ✗ Masker failed: {e}")
        return False

def test_tracker():
    """Test tracker"""
    print("\nTesting Tracker...")
    try:
        tracker = PersonTracker()
        # Simulate two detections
        detections = [
            (100, 100, 200, 300, 0.9),  # x1, y1, x2, y2, conf
            (300, 150, 400, 350, 0.85)
        ]
        tracked = tracker.update(detections)
        print(f"  ✓ Tracker initialized successfully")
        print(f"  ✓ Tracked objects: {len(tracked)} (expected 2)")

        # Test persistence
        tracked = tracker.update([])  # No detections
        print(f"  ✓ After disappearance: {len(tracked)} (should maintain for ~1 sec)")
        return True
    except Exception as e:
        print(f"  ✗ Tracker failed: {e}")
        return False

def test_integration():
    """Test full pipeline"""
    print("\nTesting Full Integration...")
    try:
        from main import PrivacyTrackingSystem
        system = PrivacyTrackingSystem()

        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        output_frame, metrics = system.process_frame(frame)

        print(f"  ✓ Full system initialized successfully")
        print(f"  ✓ Metrics: {metrics}")
        return True
    except Exception as e:
        print(f"  ✗ Integration failed: {e}")
        return False

if __name__ == '__main__':
    print("="*60)
    print("PRIVACY TRACKING SYSTEM - COMPONENT TEST")
    print("="*60)

    results = []
    results.append(("Detector", test_detector()))
    results.append(("Masker", test_masker()))
    results.append(("Tracker", test_tracker()))
    results.append(("Integration", test_integration()))

    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s} {status}")

    all_passed = all(result[1] for result in results)

    print("="*60)
    if all_passed:
        print("🎉 ALL TESTS PASSED - System ready for video processing!")
        print("\nNext step: Run with a video file")
        print("  python src/main.py --input data/your_video.mp4")
    else:
        print("⚠️  SOME TESTS FAILED - Check error messages above")
    print("="*60)
