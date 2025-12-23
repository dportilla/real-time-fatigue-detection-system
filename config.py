"""
Configuration constants for the fatigue detection system.

This module contains all tunable parameters for the detection algorithm.
Adjust these values to fine-tune the system's sensitivity.
"""

# Eye Aspect Ratio (EAR) threshold
# If EAR falls below this value, the eye is considered closed
# Typical values: 0.20 - 0.30
# Lower = more sensitive (detects partial closure)
# Higher = less sensitive (only detects full closure)
EAR_THRESHOLD = 0.25

# Number of consecutive frames the eye must be below threshold to count as closed
# This prevents false positives from blinking artifacts
# At 30 FPS: 2 frames = ~67ms
EAR_CONSEC_FRAMES = 2

# Number of consecutive frames with closed eyes to trigger FATIGUE alert
# At 30 FPS: 45 frames = 1.5 seconds
# Adjust based on desired sensitivity
FATIGUE_THRESHOLD_FRAMES = 45

# Webcam settings
CAMERA_INDEX = 0  # Default webcam (0 = first camera)
FRAME_WIDTH = 1280  # Resolution width (lower = faster processing)
FRAME_HEIGHT = 720  # Resolution height

# Display settings
FONT_SCALE = 0.7
FONT_THICKNESS = 2
NORMAL_COLOR = (0, 255, 0)  # Green in BGR
FATIGUE_COLOR = (0, 0, 255)  # Red in BGR
TEXT_COLOR = (255, 255, 255)  # White in BGR

# MediaPipe settings
DETECTION_CONFIDENCE = 0.5  # Minimum confidence for face detection (0.0 - 1.0)
TRACKING_CONFIDENCE = 0.5   # Minimum confidence for landmark tracking (0.0 - 1.0)
