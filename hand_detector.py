"""
Hand landmark detection module using MediaPipe.

This module provides optional hand tracking to complement facial fatigue detection.
When hands are visible in the frame, they are detected and landmarks are drawn.
"""

import cv2
import mediapipe as mp
import numpy as np


class HandDetector:
    """
    Detects and tracks hands using MediaPipe Hands.

    MediaPipe Hands provides 21 hand landmarks per hand.
    This is an optional feature to enhance the visual feedback of the system.
    """

    def __init__(self, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        """
        Initialize MediaPipe Hands detector.

        Args:
            max_hands: Maximum number of hands to detect (1-2)
            detection_confidence: Minimum confidence for hand detection (0.0-1.0)
            tracking_confidence: Minimum confidence for landmark tracking (0.0-1.0)
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def detect_hands(self, frame):
        """
        Detect hands in the video frame.

        Args:
            frame: BGR image from webcam (numpy array)

        Returns:
            MediaPipe results object containing hand landmarks, or None if no hands detected
        """
        # Convert BGR to RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame to detect hands
        results = self.hands.process(rgb_frame)

        return results

    def draw_hand_landmarks(self, frame, hand_results):
        """
        Draw hand landmarks and connections on the frame.

        Args:
            frame: BGR image to draw on
            hand_results: MediaPipe results object from detect_hands()
        """
        if hand_results is None or not hand_results.multi_hand_landmarks:
            return

        # Draw landmarks for each detected hand
        for hand_landmarks in hand_results.multi_hand_landmarks:
            # Draw landmarks and connections
            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )

    def draw_hand_info(self, frame, hand_results):
        """
        Draw additional information about detected hands.

        Args:
            frame: BGR image to draw on
            hand_results: MediaPipe results object from detect_hands()

        Returns:
            int: Number of hands detected
        """
        if hand_results is None or not hand_results.multi_hand_landmarks:
            return 0

        num_hands = len(hand_results.multi_hand_landmarks)

        # Display hand count
        if hand_results.multi_handedness:
            y_offset = 120  # Position below other metrics
            for idx, hand_handedness in enumerate(hand_results.multi_handedness):
                # Get hand label (Left/Right)
                handedness = hand_handedness.classification[0].label
                confidence = hand_handedness.classification[0].score

                text = f"{handedness} hand: {confidence:.2f}"
                cv2.putText(frame, text, (10, y_offset + (idx * 30)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return num_hands

    def cleanup(self):
        """Release MediaPipe resources."""
        if self.hands:
            self.hands.close()
