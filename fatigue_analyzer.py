"""
Fatigue analysis module using Eye Aspect Ratio (EAR).

This module implements the core algorithm for detecting fatigue:
1. Calculate EAR for both eyes
2. Track blinks (eye closure events)
3. Detect prolonged eye closure (fatigue indicator)
"""

import numpy as np
from scipy.spatial import distance as dist
from config import EAR_THRESHOLD, EAR_CONSEC_FRAMES, FATIGUE_THRESHOLD_FRAMES


class FatigueAnalyzer:
    """
    Analyzes eye landmarks to detect blinks and fatigue.

    Uses the Eye Aspect Ratio (EAR) algorithm proposed by Soukupová and Čech
    in their 2016 paper "Real-Time Eye Blink Detection using Facial Landmarks".
    """

    def __init__(self):
        """Initialize the analyzer with tracking variables."""
        self.blink_counter = 0  # Total number of blinks detected
        self.frame_counter = 0  # Consecutive frames with eyes closed
        self.is_eyes_closed = False  # Current state of eyes

    def calculate_ear(self, eye_landmarks):
        """
        Calculate Eye Aspect Ratio (EAR) for a single eye.

        The EAR is based on the ratio of eye height to eye width.
        When the eye is open, EAR is roughly constant (~0.3).
        When the eye closes, EAR rapidly approaches 0.

        Formula:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

        Where p1-p6 are the 6 eye landmarks:
        p1, p4 = horizontal corners (width)
        p2, p3, p5, p6 = top and bottom points (height)

        Args:
            eye_landmarks: numpy array of shape (6, 2) with eye points

        Returns:
            float: Eye Aspect Ratio value
        """
        # Compute vertical distances (eye height at two positions)
        # Points: [0]=outer, [1]=top1, [2]=top2, [3]=inner, [4]=bottom2, [5]=bottom1
        vertical_1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
        vertical_2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])

        # Compute horizontal distance (eye width)
        horizontal = dist.euclidean(eye_landmarks[0], eye_landmarks[3])

        # Calculate EAR
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

        return ear

    def update(self, left_eye, right_eye):
        """
        Update fatigue state based on current eye landmarks.

        Args:
            left_eye: Left eye landmarks (6, 2) or None
            right_eye: Right eye landmarks (6, 2) or None

        Returns:
            dict: Analysis results containing:
                - 'ear': current EAR value
                - 'blinks': total blink count
                - 'is_fatigued': boolean fatigue state
                - 'eyes_closed_frames': consecutive closed frames
        """
        # If no face detected, return previous state
        if left_eye is None or right_eye is None:
            return {
                'ear': 0.0,
                'blinks': self.blink_counter,
                'is_fatigued': False,
                'eyes_closed_frames': 0
            }

        # Calculate EAR for both eyes
        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        # Average EAR of both eyes (more robust than using just one)
        avg_ear = (left_ear + right_ear) / 2.0

        # Check if eyes are closed based on EAR threshold
        if avg_ear < EAR_THRESHOLD:
            self.frame_counter += 1
        else:
            # Eyes are open
            # Check if this is the end of a blink (closed -> open transition)
            if self.frame_counter >= EAR_CONSEC_FRAMES:
                self.blink_counter += 1

            # Reset frame counter
            self.frame_counter = 0

        # Determine if user is fatigued
        # Fatigue = eyes closed for extended period
        is_fatigued = self.frame_counter >= FATIGUE_THRESHOLD_FRAMES

        return {
            'ear': round(avg_ear, 3),
            'blinks': self.blink_counter,
            'is_fatigued': is_fatigued,
            'eyes_closed_frames': self.frame_counter
        }

    def reset(self):
        """Reset all counters (useful for restarting the session)."""
        self.blink_counter = 0
        self.frame_counter = 0
        self.is_eyes_closed = False
