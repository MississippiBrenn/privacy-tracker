"""
Privacy-Preserving Person Tracking System
Main application entry point

Integrates detection, tracking, and privacy masking into a real-time pipeline
"""
import cv2
import argparse
import time
from pathlib import Path
from typing import Optional

from detector import PersonDetector
from privacy_masker import PrivacyMasker
from tracker import PersonTracker


class PrivacyTrackingSystem:
    """
    Complete privacy-preserving tracking system

    Pipeline:
    1. Detect persons in frame
    2. Track persons across frames (maintain IDs)
    3. Detect faces within person bounding boxes
    4. Apply privacy masking to faces
    5. Visualize results with metrics
    """

    def __init__(self,
                 detector_model: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5,
                 blur_intensity: int = 51,
                 max_disappeared: int = 30,
                 privacy_method: str = 'blur',
                 mask_path: str = None):
        """
        Initialize the complete system

        Args:
            detector_model: YOLO model variant
            confidence_threshold: Minimum detection confidence
            blur_intensity: Blur kernel size for face masking
            max_disappeared: Max frames to track disappeared objects
            privacy_method: Privacy masking method ('blur', 'pixelate', 'blackout', 'hybrid', 'mask')
            mask_path: Path to mask image file (PNG/SVG) for 'mask' privacy method
        """
        print("Initializing Privacy Tracking System...")

        print("  - Loading person detector...")
        self.detector = PersonDetector(detector_model, confidence_threshold)

        print(f"  - Loading privacy masker (method: {privacy_method})...")
        self.masker = PrivacyMasker(blur_intensity, privacy_method=privacy_method, mask_path=mask_path)

        print("  - Initializing tracker...")
        self.tracker = PersonTracker(max_disappeared)

        print("System ready!\n")

        # Metrics
        self.frame_count = 0
        self.total_persons_detected = 0
        self.total_faces_masked = 0

    def process_frame(self, frame):
        """
        Process a single frame through the complete pipeline

        Args:
            frame: Input frame (BGR format)

        Returns:
            Tuple of (processed_frame, metrics_dict)
        """
        # Step 1: Detect persons
        detections = self.detector.detect(frame)
        self.total_persons_detected += len(detections)

        # Step 2: Update tracker with detections
        tracked_objects = self.tracker.update(detections)

        # Step 3: Apply privacy masking
        masked_frame, num_faces = self.masker.mask_persons(frame, detections)
        self.total_faces_masked += num_faces

        # Step 4: Visualize tracked objects with IDs
        output_frame = self.draw_tracked_objects(masked_frame, tracked_objects)

        # Compile metrics
        metrics = {
            'persons_tracked': len(tracked_objects),
            'faces_masked': num_faces,
            'total_ids_assigned': self.tracker.next_object_id
        }

        self.frame_count += 1

        return output_frame, metrics

    def draw_tracked_objects(self, frame, tracked_objects):
        """
        Draw bounding boxes and IDs on tracked persons

        Args:
            frame: Input frame
            tracked_objects: Dict of {id: (x1,y1,x2,y2)}

        Returns:
            Frame with visualizations
        """
        output = frame.copy()

        for object_id, box in tracked_objects.items():
            x1, y1, x2, y2 = box

            # Draw bounding box (green = tracked with ID)
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw ID label
            label = f"ID: {object_id}"
            cv2.putText(output, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return output

    def draw_metrics(self, frame, metrics, fps):
        """
        Draw performance metrics on frame

        Args:
            frame: Input frame
            metrics: Dictionary of current frame metrics
            fps: Current frames per second

        Returns:
            Frame with metrics overlay
        """
        # Create semi-transparent overlay for metrics
        overlay = frame.copy()
        height, width = frame.shape[:2]

        # Draw black rectangle for metrics background
        cv2.rectangle(overlay, (10, 10), (350, 140), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Draw metrics text
        y_offset = 35
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        y_offset += 25
        cv2.putText(frame, f"Persons Tracked: {metrics['persons_tracked']}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_offset += 25
        cv2.putText(frame, f"Faces Masked: {metrics['faces_masked']}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_offset += 25
        cv2.putText(frame, f"Total IDs Assigned: {metrics['total_ids_assigned']}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def process_video(self, input_path: str, output_path: Optional[str] = None,
                     display: bool = True):
        """
        Process a video file

        Args:
            input_path: Path to input video
            output_path: Path to save output video (optional)
            display: Whether to display video in window
        """
        # Open video (support both file paths and webcam)
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {input_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if input_path == 0:
            print("Processing webcam input...")
        else:
            print(f"Processing video: {input_path}")
        print(f"  Resolution: {width}x{height}")
        if fps > 0:
            print(f"  FPS: {fps}")
        if total_frames > 0:
            print(f"  Total frames: {total_frames}")
        print()

        # Setup video writer if output path specified
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Process video
        frame_times = []
        frame_num = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame and measure time
                start_time = time.time()
                output_frame, metrics = self.process_frame(frame)
                process_time = time.time() - start_time

                # Calculate FPS
                frame_times.append(process_time)
                if len(frame_times) > 30:  # Rolling average over 30 frames
                    frame_times.pop(0)
                avg_fps = 1.0 / (sum(frame_times) / len(frame_times))

                # Draw metrics
                output_frame = self.draw_metrics(output_frame, metrics, avg_fps)

                # Write to output video
                if writer:
                    writer.write(output_frame)

                # Display
                if display:
                    cv2.imshow('Privacy-Preserving Tracking', output_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\nStopped by user")
                        break

                # Progress update
                frame_num += 1
                if frame_num % 30 == 0:  # Update every 30 frames
                    if total_frames > 0:
                        progress = (frame_num / total_frames) * 100
                        print(f"Progress: {progress:.1f}% | FPS: {avg_fps:.1f} | "
                              f"Tracked: {metrics['persons_tracked']} | "
                              f"Masked: {metrics['faces_masked']}")
                    else:
                        # Webcam mode - no progress percentage
                        print(f"Frame: {frame_num} | FPS: {avg_fps:.1f} | "
                              f"Tracked: {metrics['persons_tracked']} | "
                              f"Masked: {metrics['faces_masked']}")

        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()

        # Print summary
        print("\n" + "="*60)
        print("PROCESSING COMPLETE")
        print("="*60)
        print(f"Total frames processed: {self.frame_count}")
        print(f"Total persons detected: {self.total_persons_detected}")
        print(f"Total faces masked: {self.total_faces_masked}")
        print(f"Unique IDs assigned: {self.tracker.next_object_id}")
        if output_path:
            print(f"\nOutput saved to: {output_path}")
        print("="*60)


def main():
    """Main entry point with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description='Privacy-Preserving Person Tracking System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process video with default settings (blur)
  python main.py --input video.mp4

  # Use webcam as input
  python main.py --webcam

  # Use different privacy methods
  python main.py --webcam --privacy-method blackout
  python main.py --input video.mp4 --privacy-method pixelate
  python main.py --input video.mp4 --privacy-method hybrid

  # Use fun mask overlay (kid-friendly)
  python main.py --webcam --privacy-method mask --mask data/monkey-face.svg
  python main.py --input video.mp4 --privacy-method mask --mask data/elephant-face.svg

  # Process and save output
  python main.py --input video.mp4 --output output.mp4

  # Use larger YOLO model for better accuracy
  python main.py --input video.mp4 --model yolov8m.pt

  # Adjust confidence threshold and blur intensity
  python main.py --input video.mp4 --confidence 0.7 --blur 99
        """
    )

    parser.add_argument('--input', '-i', default=None,
                       help='Path to input video file')
    parser.add_argument('--webcam', '-w', action='store_true',
                       help='Use webcam as input source')
    parser.add_argument('--output', '-o', default=None,
                       help='Path to output video file (optional)')
    parser.add_argument('--model', '-m', default='yolov8n.pt',
                       choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt'],
                       help='YOLO model variant (n=fastest, l=most accurate)')
    parser.add_argument('--confidence', '-c', type=float, default=0.5,
                       help='Detection confidence threshold (0-1)')
    parser.add_argument('--blur', '-b', type=int, default=51,
                       help='Blur intensity (odd number, higher=more blur)')
    parser.add_argument('--privacy-method', '-p', default='blur',
                       choices=['blur', 'pixelate', 'blackout', 'hybrid', 'mask'],
                       help='Privacy masking method: blur (default), pixelate, blackout (solid black), hybrid (pixelate+blur), or mask (fun overlay)')
    parser.add_argument('--mask', default=None,
                       help='Path to mask image file (PNG/SVG) for mask privacy method')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable video display window')

    args = parser.parse_args()

    # Validate input source
    if args.webcam and args.input:
        print("Error: Cannot specify both --webcam and --input")
        return
    if not args.webcam and not args.input:
        print("Error: Must specify either --webcam or --input")
        return

    # Validate input file exists (if not using webcam)
    if not args.webcam and not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        return

    # Validate mask privacy method
    if args.privacy_method == 'mask' and not args.mask:
        print("Error: --mask must be specified when using 'mask' privacy method")
        return

    # Initialize system
    system = PrivacyTrackingSystem(
        detector_model=args.model,
        confidence_threshold=args.confidence,
        blur_intensity=args.blur,
        privacy_method=args.privacy_method,
        mask_path=args.mask
    )

    # Process video
    input_source = 0 if args.webcam else args.input
    system.process_video(
        input_path=input_source,
        output_path=args.output,
        display=not args.no_display
    )


if __name__ == '__main__':
    main()
