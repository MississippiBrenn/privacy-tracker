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
    Applies Gaussian blur for irreversible anonymization
    """

    def __init__(self, blur_intensity: int = 51):
        """
        Initialize the privacy masker

        Args:
            blur_intensity: Kernel size for Gaussian blur (must be odd number)
                          Higher = more blurred, but slower
        """
        # Load pre-trained Haar Cascade for face detection
        # This is a classical ML approach using hand-crafted features
        # Fast but less accurate than deep learning (acceptable trade-off for speed)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.blur_intensity = blur_intensity if blur_intensity % 2 == 1 else blur_intensity + 1

    def detect_faces_in_region(self, frame: np.ndarray, person_box: Tuple[int, int, int, int]
                               ) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces within a person's bounding box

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

        # Detect faces in the ROI
        # Parameters:
        # - scaleFactor: How much image size is reduced at each scale (1.1 = 10% reduction)
        # - minNeighbors: How many neighbors each candidate rectangle should have
        #                 Higher = fewer false positives but might miss some faces
        faces = self.face_cascade.detectMultiScale(
            gray_roi,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)  # Minimum face size to detect
        )

        # Convert ROI coordinates to absolute frame coordinates
        absolute_faces = []
        for (x, y, w, h) in faces:
            absolute_faces.append((x1 + x, y1 + y, w, h))

        return absolute_faces

    def apply_blur(self, frame: np.ndarray, face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Apply Gaussian blur to a face region

        Args:
            frame: Input frame (modified in-place for performance)
            face_box: Face bounding box as (x, y, w, h)

        Returns:
            Frame with blurred face region
        """
        x, y, w, h = face_box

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

            # Blur each detected face
            for face in faces:
                masked_frame = self.apply_blur(masked_frame, face)
                total_faces += 1

        return masked_frame, total_faces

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
        x, y, w, h = face_box

        # Extract face region
        face_region = frame[y:y+h, x:x+w]

        # Resize down then up to create pixelation effect
        temp = cv2.resize(face_region, (pixel_size, pixel_size), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

        frame[y:y+h, x:x+w] = pixelated

        return frame
