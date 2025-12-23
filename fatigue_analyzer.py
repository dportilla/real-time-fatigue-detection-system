"""
Fatigue analysis module using Eye Aspect Ratio (EAR).

This module implements an improved algorithm for detecting fatigue:
1. Calculate EAR for both eyes
2. Apply moving average filter to reduce noise
3. Track blinks using state machine (reduces false positives)
4. Detect prolonged eye closure (fatigue indicator)

Key improvements over basic EAR:
- Moving average smoothing eliminates jitter from head movement
- State-based blink detection prevents noise spikes from counting as blinks
- Duration constraints separate real blinks from artifacts
- Cooldown period prevents double-counting
"""

import numpy as np
from scipy.spatial import distance as dist
from collections import deque
from config import (
    EAR_THRESHOLD,
    EAR_SMOOTHING_FRAMES,
    BLINK_MIN_FRAMES,
    BLINK_MAX_FRAMES,
    BLINK_COOLDOWN_FRAMES,
    FATIGUE_THRESHOLD_FRAMES
)


class FatigueAnalyzer:
    """
    Analyzes eye landmarks to detect blinks and fatigue.

    Uses the Eye Aspect Ratio (EAR) algorithm proposed by Soukupová and Čech
    in their 2016 paper "Real-Time Eye Blink Detection using Facial Landmarks".

    Enhanced with:
    - Moving average filter for noise reduction
    - State machine for robust blink detection
    - Duration-based validation to reduce false positives
    """

    # Blink state machine states
    STATE_OPEN = "OPEN"           # Eyes are open
    STATE_CLOSING = "CLOSING"     # Eyes closing (potential blink start)
    STATE_CLOSED = "CLOSED"       # Eyes confirmed closed
    STATE_COOLDOWN = "COOLDOWN"   # After blink, preventing double-count

    def __init__(self):
        """Initialize the analyzer with tracking variables."""
        # Blink and fatigue counters
        self.blink_counter = 0
        self.total_frames = 0

        # State machine for blink detection
        self.blink_state = self.STATE_OPEN
        self.closed_frames = 0          # Consecutive frames with eyes closed
        self.cooldown_frames = 0        # Frames remaining in cooldown

        # Moving average buffer for EAR smoothing
        # Using deque for efficient O(1) append and popleft operations
        self.ear_history = deque(maxlen=EAR_SMOOTHING_FRAMES)

        # Initialize with neutral EAR values (eyes open)
        # This prevents false detection on first frames
        for _ in range(EAR_SMOOTHING_FRAMES):
            self.ear_history.append(0.3)

        # Fatigue tracking
        self.fatigue_frame_counter = 0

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
        # Adding small epsilon to denominator to avoid division by zero
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)

        return ear

    def get_smoothed_ear(self):
        """
        Calculate moving average of EAR over recent frames.

        This smoothing reduces noise from:
        - Camera jitter
        - Small head movements
        - Lighting changes
        - Landmark detection variations

        Returns:
            float: Smoothed EAR value (average of last N frames)
        """
        if len(self.ear_history) == 0:
            return 0.3  # Default for open eyes

        return np.mean(self.ear_history)

    def update_blink_state(self, smoothed_ear):
        """
        Update blink detection state machine.

        State transitions:
        OPEN -> CLOSING: EAR drops below threshold
        CLOSING -> CLOSED: Stayed below threshold for BLINK_MIN_FRAMES
        CLOSED -> OPEN: EAR rises above threshold (blink counted if duration valid)
        OPEN -> COOLDOWN: After successful blink detection
        COOLDOWN -> OPEN: After cooldown period expires

        This approach significantly reduces false positives by:
        1. Requiring sustained closure (not just single-frame spike)
        2. Validating blink duration (too short = noise, too long = fatigue)
        3. Preventing re-detection of same blink

        Args:
            smoothed_ear: Current smoothed EAR value

        Returns:
            bool: True if a new blink was detected this frame
        """
        blink_detected = False

        # Handle cooldown state (prevent double-counting)
        if self.blink_state == self.STATE_COOLDOWN:
            self.cooldown_frames -= 1
            if self.cooldown_frames <= 0:
                self.blink_state = self.STATE_OPEN
                self.closed_frames = 0
            return False

        # Check if eyes are currently closed
        eyes_closed = smoothed_ear < EAR_THRESHOLD

        # State machine logic
        if self.blink_state == self.STATE_OPEN:
            if eyes_closed:
                # Transition to CLOSING state
                self.blink_state = self.STATE_CLOSING
                self.closed_frames = 1

        elif self.blink_state == self.STATE_CLOSING:
            if eyes_closed:
                self.closed_frames += 1
                # Confirm closed state after minimum frames
                if self.closed_frames >= BLINK_MIN_FRAMES:
                    self.blink_state = self.STATE_CLOSED
            else:
                # Eyes opened before reaching minimum - probably noise
                self.blink_state = self.STATE_OPEN
                self.closed_frames = 0

        elif self.blink_state == self.STATE_CLOSED:
            if eyes_closed:
                self.closed_frames += 1
                # Check if closure is too long (fatigue, not blink)
                if self.closed_frames > BLINK_MAX_FRAMES:
                    # This is fatigue or intentional closure, not a blink
                    # Keep state as CLOSED, will transition when eyes open
                    pass
            else:
                # Eyes opening - check if this was a valid blink
                if BLINK_MIN_FRAMES <= self.closed_frames <= BLINK_MAX_FRAMES:
                    # Valid blink detected!
                    blink_detected = True
                    self.blink_counter += 1

                    # Enter cooldown to prevent double-counting
                    self.blink_state = self.STATE_COOLDOWN
                    self.cooldown_frames = BLINK_COOLDOWN_FRAMES
                else:
                    # Duration was invalid, reset
                    self.blink_state = self.STATE_OPEN

                self.closed_frames = 0

        return blink_detected

    def update(self, left_eye, right_eye):
        """
        Update fatigue state based on current eye landmarks.

        Process:
        1. Calculate raw EAR for both eyes
        2. Add to moving average buffer
        3. Get smoothed EAR value
        4. Update blink state machine
        5. Check for fatigue (prolonged closure)

        Args:
            left_eye: Left eye landmarks (6, 2) or None
            right_eye: Right eye landmarks (6, 2) or None

        Returns:
            dict: Analysis results containing:
                - 'ear': current smoothed EAR value
                - 'ear_raw': unsmoothed EAR (for debugging)
                - 'blinks': total blink count
                - 'is_fatigued': boolean fatigue state
                - 'fatigue_frames': consecutive fatigue frames
                - 'blink_state': current state machine state
                - 'last_blink': True if blink detected this frame
        """
        self.total_frames += 1

        # If no face detected, maintain previous state but don't update
        if left_eye is None or right_eye is None:
            return {
                'ear': self.get_smoothed_ear(),
                'ear_raw': 0.0,
                'blinks': self.blink_counter,
                'is_fatigued': False,
                'fatigue_frames': 0,
                'blink_state': 'NO_FACE',
                'last_blink': False
            }

        # Calculate EAR for both eyes
        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        # Average EAR of both eyes (more robust than using just one)
        raw_ear = (left_ear + right_ear) / 2.0

        # Add to moving average buffer
        self.ear_history.append(raw_ear)

        # Get smoothed EAR value
        smoothed_ear = self.get_smoothed_ear()

        # Update blink detection state machine
        blink_detected = self.update_blink_state(smoothed_ear)

        # Update fatigue detection
        # Fatigue is detected when eyes stay closed for extended period
        # This is independent of blink detection
        if smoothed_ear < EAR_THRESHOLD:
            self.fatigue_frame_counter += 1
        else:
            # Reset fatigue counter when eyes open
            self.fatigue_frame_counter = 0

        # Determine if user is fatigued
        is_fatigued = self.fatigue_frame_counter >= FATIGUE_THRESHOLD_FRAMES

        return {
            'ear': round(smoothed_ear, 3),
            'ear_raw': round(raw_ear, 3),
            'blinks': self.blink_counter,
            'is_fatigued': is_fatigued,
            'fatigue_frames': self.fatigue_frame_counter,
            'blink_state': self.blink_state,
            'last_blink': blink_detected
        }

    def reset(self):
        """
        Reset all counters and state.

        Useful for:
        - Starting a new monitoring session
        - User-requested reset
        - Clearing accumulated state
        """
        self.blink_counter = 0
        self.total_frames = 0
        self.blink_state = self.STATE_OPEN
        self.closed_frames = 0
        self.cooldown_frames = 0
        self.fatigue_frame_counter = 0

        # Reset EAR history to neutral values
        self.ear_history.clear()
        for _ in range(EAR_SMOOTHING_FRAMES):
            self.ear_history.append(0.3)

    def get_statistics(self):
        """
        Get session statistics.

        Returns:
            dict: Statistics including blinks, total frames, blink rate
        """
        blink_rate = 0.0
        if self.total_frames > 0:
            # Calculate blinks per minute
            seconds = self.total_frames / 30.0  # Assuming ~30 FPS
            if seconds > 0:
                blink_rate = (self.blink_counter / seconds) * 60.0

        return {
            'total_blinks': self.blink_counter,
            'total_frames': self.total_frames,
            'blink_rate_per_minute': round(blink_rate, 1),
            'current_state': self.blink_state
        }
