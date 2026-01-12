"""
Privacy Masking Module
Detects faces within person bounding boxes and applies privacy-preserving blur
"""
import cv2
import numpy as np
from typing import List, Tuple


class PrivacyMasker:
    """
    Detects and masks faces to preserve privacy

    Uses Haar Cascade for face detection (fast, classical CV approach)
    Applies various masking methods: blur, pixelate, blackout, or hybrid
    """

    def __init__(self, blur_intensity: int = 51, privacy_method: str = 'blur',
                 expand_factor: float = 1.3, mask_path: str = None):
        """
        Initialize the privacy masker

        Args:
            blur_intensity: Kernel size for Gaussian blur (must be odd number)
                          Higher = more blurred, but slower
            privacy_method: Method to use - 'blur', 'pixelate', 'blackout', 'hybrid', or 'mask'
            expand_factor: How much to expand the face box (1.0 = exact, 1.3 = 30% larger)
            mask_path: Path to mask image file (PNG/SVG) for 'mask' privacy method
        """
        # Load pre-trained Haar Cascades for face detection
        # Frontal face detector - detects faces looking directly at camera
        self.face_cascade_frontal = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        # Profile face detector - detects faces turned to the side
        self.face_cascade_profile = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )

        self.blur_intensity = blur_intensity if blur_intensity % 2 == 1 else blur_intensity + 1
        self.privacy_method = privacy_method
        self.expand_factor = expand_factor
        self.mask_image = None

        # Load mask image if using mask privacy method
        if privacy_method == 'mask' and mask_path:
            self.mask_image = self._load_mask_image(mask_path)

    def _load_mask_image(self, mask_path: str) -> np.ndarray:
        """
        Load mask image from file (supports PNG and SVG)

        Args:
            mask_path: Path to mask image file

        Returns:
            Mask image as numpy array with alpha channel (BGRA)
        """
        import os
        if not os.path.exists(mask_path):
            print(f"Warning: Mask file not found: {mask_path}")
            return None

        # Handle SVG files
        if mask_path.lower().endswith('.svg'):
            try:
                import cairosvg
                from PIL import Image
                import io

                # Convert SVG to PNG in memory
                png_data = cairosvg.svg2png(url=mask_path, output_width=400, output_height=400)
                pil_image = Image.open(io.BytesIO(png_data))

                # Convert to numpy array (RGBA)
                mask_rgba = np.array(pil_image)
                # Convert RGBA to BGRA for OpenCV
                mask_bgra = cv2.cvtColor(mask_rgba, cv2.COLOR_RGBA2BGRA)
                return mask_bgra
            except ImportError:
                print("Warning: cairosvg not installed. Install with: pip install cairosvg")
                print("Falling back to PNG support only")
                return None
            except Exception as e:
                print(f"Warning: Failed to load SVG mask: {e}")
                return None

        # Handle PNG files
        else:
            # Load with alpha channel
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask is None:
                print(f"Warning: Failed to load mask image: {mask_path}")
                return None

            # Ensure image has alpha channel
            if mask.shape[2] == 3:
                # Add alpha channel (fully opaque)
                alpha = np.ones((mask.shape[0], mask.shape[1], 1), dtype=mask.dtype) * 255
                mask = np.concatenate([mask, alpha], axis=2)

            return mask

    def detect_faces_in_region(self, frame: np.ndarray, person_box: Tuple[int, int, int, int]
                               ) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces within a person's bounding box using both frontal and profile detectors

        Args:
            frame: Full frame image
            person_box: Person bounding box as (x1, y1, x2, y2)

        Returns:
            List of face boxes as (x, y, w, h) in absolute frame coordinates
        """
        x1, y1, x2, y2 = person_box

        # Extract person region of interest (ROI)
        # This reduces search space and improves performance
        person_roi = frame[y1:y2, x1:x2]

        # Convert to grayscale (Haar cascades work on grayscale)
        gray_roi = cv2.cvtColor(person_roi, cv2.COLOR_BGR2GRAY)

        # Detect frontal faces
        frontal_faces = self.face_cascade_frontal.detectMultiScale(
            gray_roi,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Detect profile faces (left-facing)
        profile_faces = self.face_cascade_profile.detectMultiScale(
            gray_roi,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Detect profile faces (right-facing) by flipping the image
        flipped_roi = cv2.flip(gray_roi, 1)
        profile_faces_flipped = self.face_cascade_profile.detectMultiScale(
            flipped_roi,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Convert ROI coordinates to absolute frame coordinates
        absolute_faces = []

        # Add frontal faces
        for (x, y, w, h) in frontal_faces:
            absolute_faces.append((x1 + x, y1 + y, w, h))

        # Add left-facing profile faces
        for (x, y, w, h) in profile_faces:
            absolute_faces.append((x1 + x, y1 + y, w, h))

        # Add right-facing profile faces (flip x-coordinate back)
        roi_width = x2 - x1
        for (x, y, w, h) in profile_faces_flipped:
            # Convert flipped x back to original coordinate
            original_x = roi_width - x - w
            absolute_faces.append((x1 + original_x, y1 + y, w, h))

        # Remove duplicate detections (when same face detected by multiple cascades)
        absolute_faces = self._remove_overlapping_faces(absolute_faces)

        return absolute_faces

    def _remove_overlapping_faces(self, faces: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        """
        Remove duplicate face detections that overlap significantly
        Uses Non-Maximum Suppression (NMS) to keep only the best detection

        Args:
            faces: List of face boxes as (x, y, w, h)

        Returns:
            Filtered list of face boxes with overlaps removed
        """
        if len(faces) == 0:
            return []

        # Convert to (x1, y1, x2, y2) format for easier IoU calculation
        boxes = []
        for (x, y, w, h) in faces:
            boxes.append([x, y, x + w, y + h])

        # Simple NMS: keep faces that don't overlap too much
        keep = []
        boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)  # Sort by area

        while len(boxes) > 0:
            # Keep the largest box
            current = boxes[0]
            keep.append(current)
            boxes = boxes[1:]

            # Remove boxes that overlap significantly with current
            filtered_boxes = []
            for box in boxes:
                iou = self._calculate_iou(current, box)
                if iou < 0.3:  # Keep if overlap is less than 30%
                    filtered_boxes.append(box)
            boxes = filtered_boxes

        # Convert back to (x, y, w, h) format
        result = []
        for box in keep:
            x1, y1, x2, y2 = box
            result.append((x1, y1, x2 - x1, y2 - y1))

        return result

    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) between two boxes

        Args:
            box1: First box as [x1, y1, x2, y2]
            box2: Second box as [x1, y1, x2, y2]

        Returns:
            IoU value between 0 and 1
        """
        # Calculate intersection
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        # Calculate union
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        if union == 0:
            return 0

        return intersection / union

    def expand_face_box(self, face_box: Tuple[int, int, int, int],
                       frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """
        Expand face bounding box for better privacy coverage

        Args:
            face_box: Original face box as (x, y, w, h)
            frame_shape: Frame dimensions as (height, width)

        Returns:
            Expanded face box as (x, y, w, h)
        """
        x, y, w, h = face_box
        frame_height, frame_width = frame_shape[:2]

        # Calculate expansion
        expand_w = int(w * (self.expand_factor - 1.0) / 2)
        expand_h = int(h * (self.expand_factor - 1.0) / 2)

        # Expand box while keeping within frame bounds
        new_x = max(0, x - expand_w)
        new_y = max(0, y - expand_h)
        new_w = min(w + 2 * expand_w, frame_width - new_x)
        new_h = min(h + 2 * expand_h, frame_height - new_y)

        return (new_x, new_y, new_w, new_h)

    def apply_blur(self, frame: np.ndarray, face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Apply Gaussian blur to a face region

        Args:
            frame: Input frame (modified in-place for performance)
            face_box: Face bounding box as (x, y, w, h)

        Returns:
            Frame with blurred face region
        """
        # Expand face box for better coverage
        x, y, w, h = self.expand_face_box(face_box, frame.shape)

        # Extract face region
        face_region = frame[y:y+h, x:x+w]

        # Apply Gaussian blur
        # Gaussian blur is irreversible and industry standard for privacy
        # Alternative approaches: pixelation, solid color box
        blurred_face = cv2.GaussianBlur(
            face_region,
            (self.blur_intensity, self.blur_intensity),
            0
        )

        # Replace original region with blurred version
        frame[y:y+h, x:x+w] = blurred_face

        return frame

    def mask_persons(self, frame: np.ndarray, person_detections: List[Tuple]
                    ) -> Tuple[np.ndarray, int]:
        """
        Detect and mask faces for all detected persons

        Args:
            frame: Input frame
            person_detections: List of person boxes as (x1, y1, x2, y2, confidence)

        Returns:
            Tuple of (masked_frame, num_faces_masked)
        """
        masked_frame = frame.copy()
        total_faces = 0

        for detection in person_detections:
            x1, y1, x2, y2 = detection[:4]

            # Detect faces within this person's bounding box
            faces = self.detect_faces_in_region(masked_frame, (x1, y1, x2, y2))

            # Apply selected privacy method to each detected face
            for face in faces:
                if self.privacy_method == 'blur':
                    masked_frame = self.apply_blur(masked_frame, face)
                elif self.privacy_method == 'pixelate':
                    masked_frame = self.apply_pixelation(masked_frame, face)
                elif self.privacy_method == 'blackout':
                    masked_frame = self.apply_blackout(masked_frame, face)
                elif self.privacy_method == 'hybrid':
                    masked_frame = self.apply_hybrid(masked_frame, face)
                elif self.privacy_method == 'mask':
                    masked_frame = self.apply_mask(masked_frame, face)
                total_faces += 1

        return masked_frame, total_faces

    def apply_blackout(self, frame: np.ndarray, face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Apply solid black box for maximum privacy

        Args:
            frame: Input frame (modified in-place for performance)
            face_box: Face bounding box as (x, y, w, h)

        Returns:
            Frame with blacked-out face region
        """
        # Expand face box for better coverage
        x, y, w, h = self.expand_face_box(face_box, frame.shape)

        # Apply solid black rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 0), -1)

        return frame

    def apply_pixelation(self, frame: np.ndarray, face_box: Tuple[int, int, int, int],
                        pixel_size: int = 15) -> np.ndarray:
        """
        Alternative privacy method: Pixelation instead of blur

        Args:
            frame: Input frame
            face_box: Face bounding box as (x, y, w, h)
            pixel_size: Size of pixelation blocks

        Returns:
            Frame with pixelated face
        """
        # Expand face box for better coverage
        x, y, w, h = self.expand_face_box(face_box, frame.shape)

        # Extract face region
        face_region = frame[y:y+h, x:x+w]

        # Resize down then up to create pixelation effect
        temp = cv2.resize(face_region, (pixel_size, pixel_size), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

        frame[y:y+h, x:x+w] = pixelated

        return frame

    def apply_hybrid(self, frame: np.ndarray, face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Hybrid approach: Pixelation + Heavy blur for maximum privacy

        Args:
            frame: Input frame
            face_box: Face bounding box as (x, y, w, h)

        Returns:
            Frame with hybrid privacy masking
        """
        # First apply pixelation
        frame = self.apply_pixelation(frame, face_box, pixel_size=10)
        # Then apply heavy blur on top
        frame = self.apply_blur(frame, face_box)
        return frame

    def apply_mask(self, frame: np.ndarray, face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Apply fun mask overlay (e.g., monkey or elephant) over face
        Perfect for kid-friendly applications

        Args:
            frame: Input frame
            face_box: Face bounding box as (x, y, w, h)

        Returns:
            Frame with mask overlay applied
        """
        if self.mask_image is None:
            # Fall back to blur if no mask loaded
            return self.apply_blur(frame, face_box)

        # Expand mask to 2x size for better coverage
        x, y, w, h = face_box

        # Calculate 2x expansion (100% larger)
        expand_w = int(w * 0.5)  # 50% on each side = 2x total
        expand_h = int(h * 0.5)

        # Apply expansion
        x = x - expand_w
        y = y - expand_h
        w = w + 2 * expand_w
        h = h + 2 * expand_h

        # Ensure coordinates are within frame bounds
        frame_h, frame_w = frame.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame_w - x)
        h = min(h, frame_h - y)

        # Resize mask to match face size
        resized_mask = cv2.resize(self.mask_image, (w, h), interpolation=cv2.INTER_AREA)

        # Extract alpha channel
        if resized_mask.shape[2] == 4:
            mask_rgb = resized_mask[:, :, :3]
            alpha = resized_mask[:, :, 3] / 255.0  # Normalize to 0-1
        else:
            mask_rgb = resized_mask
            alpha = np.ones((h, w), dtype=np.float32)

        # Get face region from frame
        face_region = frame[y:y+h, x:x+w]

        # Alpha blend: result = alpha * mask + (1 - alpha) * background
        for c in range(3):  # For each color channel
            face_region[:, :, c] = (alpha * mask_rgb[:, :, c] +
                                   (1 - alpha) * face_region[:, :, c])

        # Put blended region back into frame
        frame[y:y+h, x:x+w] = face_region

        return frame
