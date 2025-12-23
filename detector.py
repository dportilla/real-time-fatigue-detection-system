"""
Facial landmark detection module using MediaPipe.

This module handles face detection and extracts eye landmarks needed
for Eye Aspect Ratio (EAR) calculation.
"""

import cv2
import mediapipe as mp
import numpy as np
from config import DETECTION_CONFIDENCE, TRACKING_CONFIDENCE


class FaceDetector:
    """
    Detects faces and extracts eye landmarks using MediaPipe Face Mesh.

    MediaPipe provides 468 facial landmarks. We use specific indices
    for the left and right eyes to calculate EAR.
    """

    # MediaPipe Face Mesh landmark indices for eyes
    # These indices correspond to the 6 key points around each eye
    # Format: [outer_corner, top1, top2, inner_corner, bottom2, bottom1]
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def __init__(self):
        """Initialize MediaPipe Face Mesh detector."""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,  # Only track one face for efficiency
            refine_landmarks=True,  # Get more accurate iris landmarks
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE
        )

    def get_eye_landmarks(self, frame):
        """
        Extract eye landmarks from a video frame.

        Args:
            frame: BGR image from webcam (numpy array)

        Returns:
            tuple: (left_eye_points, right_eye_points, face_landmarks, results)
                   - left_eye, right_eye: numpy arrays of shape (6, 2)
                   - face_landmarks: MediaPipe face_landmarks object (for drawing)
                   - results: Full MediaPipe results object
                   Returns (None, None, None, None) if no face detected
        """
        # Convert BGR to RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame to detect facial landmarks
        results = self.face_mesh.process(rgb_frame)

        # Check if any face was detected
        if not results.multi_face_landmarks:
            return None, None, None, None

        # Get the first (and only) face's landmarks
        face_landmarks = results.multi_face_landmarks[0]

        # Get frame dimensions for converting normalized coordinates to pixels
        h, w = frame.shape[:2]

        # Extract left eye landmarks
        left_eye = []
        for idx in self.LEFT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            # Convert normalized coordinates [0, 1] to pixel coordinates
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            left_eye.append([x, y])

        # Extract right eye landmarks
        right_eye = []
        for idx in self.RIGHT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            right_eye.append([x, y])

        return np.array(left_eye), np.array(right_eye), face_landmarks, results

    def draw_eye_landmarks(self, frame, left_eye, right_eye):
        """
        Draw eye landmarks on the frame for visualization.

        Args:
            frame: BGR image to draw on
            left_eye: Left eye landmarks array (6, 2) or None
            right_eye: Right eye landmarks array (6, 2) or None
        """
        # Draw left eye landmarks
        if left_eye is not None and len(left_eye) > 0:
            for point in left_eye:
                # Ensure point is converted to integer tuple
                pt = (int(point[0]), int(point[1]))
                cv2.circle(frame, pt, 2, (0, 255, 0), -1)

            # Draw convex hull around left eye for better visualization
            hull = cv2.convexHull(left_eye)
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 1)

        # Draw right eye landmarks
        if right_eye is not None and len(right_eye) > 0:
            for point in right_eye:
                # Ensure point is converted to integer tuple
                pt = (int(point[0]), int(point[1]))
                cv2.circle(frame, pt, 2, (0, 255, 0), -1)

            # Draw convex hull around right eye
            hull = cv2.convexHull(right_eye)
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 1)

    def draw_face_mesh(self, frame, face_landmarks):
        """
        Draw the complete face mesh on the frame.

        This provides a comprehensive visualization of all 468 facial landmarks
        detected by MediaPipe, giving better visual feedback.

        Args:
            frame: BGR image to draw on
            face_landmarks: MediaPipe face_landmarks object or None
        """
        if face_landmarks is None:
            return

        # Get frame dimensions
        h, w = frame.shape[:2]

        # Draw all face mesh landmarks as small points
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            # Draw subtle dots for all landmarks (very small, semi-transparent effect via color)
            cv2.circle(frame, (x, y), 1, (128, 128, 128), -1)

        # Highlight specific facial features with different colors
        # Eyes (already handled separately, but we can make them stand out)
        eye_color = (0, 255, 255)  # Yellow for eyes

        # Draw eye contours
        for idx in self.LEFT_EYE_INDICES + self.RIGHT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 2, eye_color, -1)

        # Draw lips outline (optional, for better face tracking visualization)
        # Upper lip: 61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291
        # Lower lip: 146, 91, 181, 84, 17, 314, 405, 321, 375, 291
        lip_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                       146, 91, 181, 84, 17, 314, 405, 321, 375]
        lip_color = (255, 100, 100)  # Light blue for lips

        for idx in lip_indices:
            if idx < len(face_landmarks.landmark):
                landmark = face_landmarks.landmark[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 1, lip_color, -1)

    def cleanup(self):
        """Release MediaPipe resources."""
        if self.face_mesh:
            self.face_mesh.close()
