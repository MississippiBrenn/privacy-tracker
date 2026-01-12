"""
Multi-Object Tracking Module
Maintains consistent IDs for detected persons across video frames
"""
import numpy as np
from typing import List, Tuple, Dict
from scipy.optimize import linear_sum_assignment


class PersonTracker:
    """
    Tracks multiple persons across frames using centroid tracking + IoU matching

    Combines two approaches:
    1. Centroid distance: Track objects based on their center positions
    2. IoU (Intersection over Union): Match based on bounding box overlap

    This hybrid approach balances simplicity and robustness
    """

    def __init__(self, max_disappeared: int = 30, iou_threshold: float = 0.3):
        """
        Initialize the tracker

        Args:
            max_disappeared: Max frames an object can disappear before deregistering
                           At 30 FPS, 30 frames = 1 second
            iou_threshold: Minimum IoU to consider boxes as same object
        """
        self.next_object_id = 0
        self.objects: Dict[int, Tuple[int, int, int, int]] = {}  # {id: (x1,y1,x2,y2)}
        self.disappeared: Dict[int, int] = {}  # {id: num_frames_disappeared}
        self.max_disappeared = max_disappeared
        self.iou_threshold = iou_threshold

    def register(self, box: Tuple[int, int, int, int]) -> int:
        """
        Register a new object with unique ID

        Args:
            box: Bounding box as (x1, y1, x2, y2)

        Returns:
            Assigned ID
        """
        object_id = self.next_object_id
        self.objects[object_id] = box
        self.disappeared[object_id] = 0
        self.next_object_id += 1
        return object_id

    def deregister(self, object_id: int):
        """
        Remove an object from tracking (disappeared too long)

        Args:
            object_id: ID to remove
        """
        del self.objects[object_id]
        del self.disappeared[object_id]

    @staticmethod
    def compute_iou(box1: Tuple[int, int, int, int],
                    box2: Tuple[int, int, int, int]) -> float:
        """
        Compute Intersection over Union between two boxes

        IoU is a key metric in object detection/tracking
        IoU = Area of Overlap / Area of Union
        Range: 0 (no overlap) to 1 (perfect overlap)

        Args:
            box1, box2: Bounding boxes as (x1, y1, x2, y2)

        Returns:
            IoU score (0-1)
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # Calculate intersection rectangle
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        # Calculate intersection area
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0  # No overlap

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def compute_centroid(box: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """
        Compute center point of bounding box

        Args:
            box: Bounding box as (x1, y1, x2, y2)

        Returns:
            Centroid as (cx, cy)
        """
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, detections: List[Tuple[int, int, int, int, float]]
              ) -> Dict[int, Tuple[int, int, int, int]]:
        """
        Update tracker with new detections

        This is where the core tracking logic happens:
        1. If no existing objects, register all detections
        2. If no new detections, increment disappeared counters
        3. Otherwise, match detections to existing objects using Hungarian algorithm

        Args:
            detections: List of (x1, y1, x2, y2, confidence) tuples

        Returns:
            Dictionary mapping object IDs to bounding boxes
        """
        # Case 1: No detections in this frame
        if len(detections) == 0:
            # Increment disappeared counter for all tracked objects
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1

                # Deregister if disappeared too long
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            return self.objects

        # Extract boxes (remove confidence score)
        input_boxes = [det[:4] for det in detections]

        # Case 2: No existing objects, register all detections
        if len(self.objects) == 0:
            for box in input_boxes:
                self.register(box)
            return self.objects

        # Case 3: Match detections to existing objects
        object_ids = list(self.objects.keys())
        object_boxes = list(self.objects.values())

        # Build cost matrix using IoU + centroid distance
        # Lower cost = better match
        cost_matrix = np.zeros((len(object_boxes), len(input_boxes)))

        for i, obj_box in enumerate(object_boxes):
            for j, det_box in enumerate(input_boxes):
                iou = self.compute_iou(obj_box, det_box)

                # Compute centroid distance (normalized by frame diagonal)
                obj_centroid = self.compute_centroid(obj_box)
                det_centroid = self.compute_centroid(det_box)
                distance = np.sqrt(
                    (obj_centroid[0] - det_centroid[0])**2 +
                    (obj_centroid[1] - det_centroid[1])**2
                )

                # Cost is inverse of IoU plus normalized distance
                # High IoU and low distance = low cost = good match
                cost_matrix[i, j] = (1 - iou) + (distance / 1000)

        # Use Hungarian algorithm to find optimal assignment
        # This solves the assignment problem in O(n^3) time
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        # Track which objects and detections were matched
        used_rows = set()
        used_cols = set()

        for row, col in zip(row_indices, col_indices):
            # Only accept match if IoU is above threshold
            obj_box = object_boxes[row]
            det_box = input_boxes[col]
            iou = self.compute_iou(obj_box, det_box)

            if iou >= self.iou_threshold:
                object_id = object_ids[row]
                self.objects[object_id] = det_box
                self.disappeared[object_id] = 0

                used_rows.add(row)
                used_cols.add(col)

        # Handle unmatched existing objects (disappeared)
        unused_rows = set(range(len(object_boxes))) - used_rows
        for row in unused_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1

            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

        # Handle unmatched detections (new objects)
        unused_cols = set(range(len(input_boxes))) - used_cols
        for col in unused_cols:
            self.register(input_boxes[col])

        return self.objects
