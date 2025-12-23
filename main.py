"""
Real-Time Visual Fatigue Detection System

CS50 Final Project
Author: David Portilla

This application monitors eye activity through a webcam to detect signs of fatigue.
It uses the Eye Aspect Ratio (EAR) algorithm to track blinks and prolonged eye closure.

Usage:
    python main.py

Controls:
    - Press 'q' to quit
    - Press 'r' to reset blink counter
    - Press 'm' to toggle camera/landmarks mode
"""

import cv2
import numpy as np
import sys
from detector import FaceDetector
from hand_detector import HandDetector
from fatigue_analyzer import FatigueAnalyzer
from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    FONT_SCALE,
    FONT_THICKNESS,
    NORMAL_COLOR,
    FATIGUE_COLOR,
    TEXT_COLOR,
    EAR_THRESHOLD,
    EAR_SMOOTHING_FRAMES,
    BLINK_MIN_FRAMES,
    BLINK_MAX_FRAMES,
    FATIGUE_THRESHOLD_FRAMES
)


def draw_overlay(frame, results):
    """
    Draw real-time information overlay on the video frame.

    Displays:
    - Smoothed EAR value (with noise reduction)
    - Blink counter (using improved detection)
    - Fatigue status (color-coded)
    - Blink state machine status (for debugging)
    - Visual EAR level bar with threshold indicator

    Args:
        frame: Video frame to draw on
        results: Dictionary containing analysis results from FatigueAnalyzer
    """
    # Extract results from improved analyzer
    ear = results['ear']                    # Smoothed EAR value
    ear_raw = results.get('ear_raw', ear)   # Raw EAR (optional, for debugging)
    blinks = results['blinks']
    is_fatigued = results['is_fatigued']
    fatigue_frames = results.get('fatigue_frames', 0)
    blink_state = results.get('blink_state', 'UNKNOWN')
    last_blink = results.get('last_blink', False)

    # Determine status color based on fatigue state
    status_color = FATIGUE_COLOR if is_fatigued else NORMAL_COLOR
    status_text = "FATIGUED!" if is_fatigued else "NORMAL"

    # Display smoothed EAR value (top-left)
    # This is the noise-reduced value used for detection
    ear_text = f"EAR: {ear:.3f}"
    cv2.putText(frame, ear_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)

    # Display blink counter (below EAR)
    # Flash green when blink detected for visual feedback
    blink_color = (0, 255, 0) if last_blink else TEXT_COLOR
    blink_text = f"Blinks: {blinks}"
    if last_blink:
        blink_text += " [BLINK!]"
    cv2.putText(frame, blink_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, blink_color, FONT_THICKNESS)

    # Display blink detection state (for CS50 demonstration)
    # Shows the state machine status
    state_text = f"State: {blink_state}"
    cv2.putText(frame, state_text, (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

    # Display fatigue status (top-right) - more prominent
    status_text_full = f"Status: {status_text}"
    (text_width, text_height), _ = cv2.getTextSize(
        status_text_full, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
    )
    cv2.putText(frame, status_text_full,
                (frame.shape[1] - text_width - 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, status_color, FONT_THICKNESS)

    # Display fatigue frame counter when eyes are closed
    if fatigue_frames > 0:
        fatigue_text = f"Closed: {fatigue_frames}/{FATIGUE_THRESHOLD_FRAMES} frames"
        cv2.putText(frame, fatigue_text, (frame.shape[1] - 300, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

    # Draw a visual indicator bar for EAR (bottom of screen)
    bar_width = 300
    bar_height = 25
    bar_x = 10
    bar_y = frame.shape[0] - 60

    # Background bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                  (50, 50, 50), -1)

    # EAR level bar (normalized to 0.0-0.4 range for typical EAR values)
    ear_normalized = min(max(ear / 0.4, 0.0), 1.0)
    bar_fill_width = int(bar_width * ear_normalized)
    bar_color = NORMAL_COLOR if ear >= EAR_THRESHOLD else FATIGUE_COLOR
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_fill_width, bar_y + bar_height),
                  bar_color, -1)

    # Draw threshold line (shows where EAR should be above)
    threshold_x = bar_x + int(bar_width * (EAR_THRESHOLD / 0.4))
    cv2.line(frame, (threshold_x, bar_y), (threshold_x, bar_y + bar_height),
             (255, 255, 255), 2)

    # Bar label with threshold value
    bar_label = f"EAR Level (Threshold: {EAR_THRESHOLD})"
    cv2.putText(frame, bar_label, (bar_x, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)


def main():
    """
    Main application loop.

    Sets up webcam capture, initializes detectors, and runs the real-time
    detection loop until the user quits.
    """
    print("=" * 70)
    print("  Real-Time Visual Fatigue Detection System")
    print("  CS50 Final Project - Enhanced Blink Detection")
    print("=" * 70)
    print("\nDetection Parameters:")
    print(f"  EAR Threshold: {EAR_THRESHOLD}")
    print(f"  EAR Smoothing Window: {EAR_SMOOTHING_FRAMES} frames")
    print(f"  Blink Min Duration: {BLINK_MIN_FRAMES} frames")
    print(f"  Blink Max Duration: {BLINK_MAX_FRAMES} frames")
    print(f"  Fatigue Threshold: {FATIGUE_THRESHOLD_FRAMES} frames (~{FATIGUE_THRESHOLD_FRAMES/30:.1f}s)")
    print("\nFeatures:")
    print("  ✓ Moving average EAR smoothing (reduces noise)")
    print("  ✓ State machine blink detection (reduces false positives)")
    print("  ✓ Duration-based validation (separates blinks from fatigue)")
    print("  ✓ Face mesh visualization (468 landmarks)")
    print("  ✓ Hand tracking (optional, if hands visible)")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'r' to reset counters")
    print("\nStarting webcam...")
    print("=" * 70)

    # Initialize webcam
    cap = cv2.VideoCapture(CAMERA_INDEX)

    # Set camera resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Check if camera opened successfully
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        print("Please check:")
        print("  1. Camera is connected")
        print("  2. Camera is not being used by another application")
        print("  3. Camera permissions are granted")
        sys.exit(1)

    # Initialize detector and analyzer
    print("\nInitializing detectors...")
    detector = FaceDetector()
    hand_detector = HandDetector(max_hands=2)
    analyzer = FatigueAnalyzer()

    print("✓ System ready! Look at the camera.\n")
    print("Active Visualizations:")
    print("  → Face mesh (468 landmarks - gray dots)")
    print("  → Eye contours (yellow/green with hull)")
    print("  → Hand landmarks (if hands visible)")
    print("  → Real-time metrics overlay")
    print("  → State machine status (for debugging)\n")

    # Display mode toggle (default: landmarks-only)
    show_camera = False

    # Main loop
    while True:
        # Capture frame from webcam
        ret, frame = cap.read()

        if not ret:
            print("ERROR: Failed to grab frame from camera")
            break

        # Flip frame horizontally for mirror effect (more intuitive)
        frame = cv2.flip(frame, 1)

        # Detect facial landmarks and extract eye landmarks
        left_eye, right_eye, face_landmarks, face_results = detector.get_eye_landmarks(frame)

        # Create display frame (black background if camera is off)
        display_frame = frame.copy() if show_camera else np.zeros_like(frame)

        # Analyze fatigue state based on eye landmarks
        results = analyzer.update(left_eye, right_eye)

        # Draw facial mesh for better visualization
        # This shows all 468 facial landmarks detected by MediaPipe
        detector.draw_face_mesh(display_frame, face_landmarks)

        # Draw eye landmarks with enhanced visualization (convex hull)
        detector.draw_eye_landmarks(display_frame, left_eye, right_eye)

        # Detect and draw hand landmarks if hands are present
        # This is optional - hands are only drawn if detected
        hand_results = hand_detector.detect_hands(frame)
        hand_detector.draw_hand_landmarks(display_frame, hand_results)
        hand_detector.draw_hand_info(display_frame, hand_results)

        # Draw overlay with fatigue metrics
        draw_overlay(display_frame, results)

        # Display mode indicator
        mode_text = "Mode: Camera" if show_camera else "Mode: Landmarks"
        cv2.putText(display_frame, mode_text, (10, display_frame.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

        # Display instructions
        cv2.putText(display_frame, "Press 'q' to quit | 'r' to reset | 'm' to toggle mode",
                    (10, display_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

        # Show the frame
        cv2.imshow('Fatigue Detection System', display_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\nShutting down...")
            break
        elif key == ord('r'):
            print("Counters reset!")
            analyzer.reset()
        elif key == ord('m'):
            show_camera = not show_camera
            mode = "Camera" if show_camera else "Landmarks"
            print(f"Mode: {mode}")

    # Cleanup resources
    cap.release()
    cv2.destroyAllWindows()
    detector.cleanup()
    hand_detector.cleanup()

    # Display session statistics
    print("\n" + "=" * 70)
    print("  Session Summary")
    print("=" * 70)

    stats = analyzer.get_statistics()
    print(f"  Total blinks detected: {stats['total_blinks']}")
    print(f"  Total frames processed: {stats['total_frames']}")
    print(f"  Average blink rate: {stats['blink_rate_per_minute']:.1f} blinks/minute")
    print(f"  Session duration: ~{stats['total_frames']/30:.1f} seconds")

    # Normal blink rate is 15-20 blinks/minute when alert
    # Lower rates may indicate fatigue or concentration
    if stats['blink_rate_per_minute'] > 0:
        if stats['blink_rate_per_minute'] < 10:
            print("\n  ⚠️  Low blink rate detected - possible fatigue or concentration")
        elif stats['blink_rate_per_minute'] > 25:
            print("\n  ℹ️  High blink rate - normal for conversation or eye strain")
        else:
            print("\n  ✓  Normal blink rate - alert state")

    print("\n  Thank you for using the Fatigue Detection System!")
    print("=" * 70)


if __name__ == "__main__":
    main()
