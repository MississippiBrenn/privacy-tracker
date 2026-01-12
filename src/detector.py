"""
Person Detection Module
Uses YOLO for real-time person detection in video frames
"""
import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple


class PersonDetector:
    """
    Detects persons in video frames using YOLOv8

    The YOLO (You Only Look Once) architecture processes the entire image
    in a single forward pass, making it ideal for real-time applications.
    """

    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the person detector

        Args:
            model_name: YOLOv8 model variant (n=nano, s=small, m=medium, l=large, x=xlarge)
                       nano is fastest but least accurate, xlarge is slowest but most accurate
            confidence_threshold: Minimum confidence score (0-1) to accept a detection
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        # COCO dataset class ID for 'person' is 0
        self.person_class_id = 0

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect persons in a single frame

        Args:
            frame: Input image as numpy array (BGR format from OpenCV)

        Returns:
            List of detections, each as (x1, y1, x2, y2, confidence)
            where (x1,y1) is top-left corner and (x2,y2) is bottom-right corner
        """
        # Run inference
        # verbose=False suppresses console output for cleaner CLI experience
        results = self.model(frame, verbose=False)

        detections = []

        # Process results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get class ID and confidence
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # Filter for persons only, above confidence threshold
                if class_id == self.person_class_id and confidence >= self.confidence_threshold:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    detections.append((
                        int(x1), int(y1), int(x2), int(y2), confidence
                    ))

        return detections

    def draw_detections(self, frame: np.ndarray, detections: List[Tuple],
                       color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw bounding boxes on frame (for debugging/visualization)

        Args:
            frame: Input image
            detections: List of (x1, y1, x2, y2, confidence) tuples
            color: BGR color tuple for bounding boxes

        Returns:
            Frame with bounding boxes drawn
        """
        frame_copy = frame.copy()

        for x1, y1, x2, y2, conf in detections:
            # Draw rectangle
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
            # Add confidence label
            label = f"Person: {conf:.2f}"
            cv2.putText(frame_copy, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return frame_copy
