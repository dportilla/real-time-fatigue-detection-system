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
"""

import cv2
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
    FATIGUE_THRESHOLD_FRAMES
)


def draw_overlay(frame, results):
    """
    Draw real-time information overlay on the video frame.

    Args:
        frame: Video frame to draw on
        results: Dictionary containing analysis results from FatigueAnalyzer
    """
    ear = results['ear']
    blinks = results['blinks']
    is_fatigued = results['is_fatigued']
    closed_frames = results['eyes_closed_frames']

    # Determine status color based on fatigue state
    status_color = FATIGUE_COLOR if is_fatigued else NORMAL_COLOR
    status_text = "FATIGUED!" if is_fatigued else "NORMAL"

    # Display EAR value (top-left)
    ear_text = f"EAR: {ear:.3f}"
    cv2.putText(frame, ear_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)

    # Display blink counter (below EAR)
    blink_text = f"Blinks: {blinks}"
    cv2.putText(frame, blink_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)

    # Display fatigue status (top-right) - more prominent
    status_text_full = f"Status: {status_text}"
    # Calculate text size to position it properly
    (text_width, text_height), _ = cv2.getTextSize(
        status_text_full, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
    )
    cv2.putText(frame, status_text_full,
                (frame.shape[1] - text_width - 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, status_color, FONT_THICKNESS)

    # Display closed frames counter (useful for debugging)
    if closed_frames > 0:
        closed_text = f"Eyes closed: {closed_frames} frames"
        cv2.putText(frame, closed_text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE - 0.2, TEXT_COLOR, 1)

    # Draw a visual indicator bar for EAR
    bar_width = 200
    bar_height = 20
    bar_x = 10
    bar_y = frame.shape[0] - 40

    # Background bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                  (50, 50, 50), -1)

    # EAR level bar (normalized to 0.0-0.4 range)
    ear_normalized = min(ear / 0.4, 1.0)
    bar_fill_width = int(bar_width * ear_normalized)
    bar_color = NORMAL_COLOR if ear >= EAR_THRESHOLD else FATIGUE_COLOR
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_fill_width, bar_y + bar_height),
                  bar_color, -1)

    # Threshold line
    threshold_x = bar_x + int(bar_width * (EAR_THRESHOLD / 0.4))
    cv2.line(frame, (threshold_x, bar_y), (threshold_x, bar_y + bar_height),
             (255, 255, 255), 2)

    # Bar label
    cv2.putText(frame, "EAR Level", (bar_x, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)


def main():
    """
    Main application loop.

    Sets up webcam capture, initializes detectors, and runs the real-time
    detection loop until the user quits.
    """
    print("=" * 60)
    print("Real-Time Visual Fatigue Detection System")
    print("=" * 60)
    print(f"EAR Threshold: {EAR_THRESHOLD}")
    print(f"Fatigue Threshold: {FATIGUE_THRESHOLD_FRAMES} frames")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'r' to reset counters")
    print("\nStarting webcam...")
    print("=" * 60)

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
    detector = FaceDetector()
    hand_detector = HandDetector(max_hands=2)
    analyzer = FatigueAnalyzer()

    print("System ready! Look at the camera.")
    print("\nFeatures enabled:")
    print("  - Face mesh visualization")
    print("  - Eye tracking and EAR calculation")
    print("  - Hand landmark detection (optional)")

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

        # Analyze fatigue state based on eye landmarks
        results = analyzer.update(left_eye, right_eye)

        # Draw facial mesh for better visualization
        # This shows all 468 facial landmarks detected by MediaPipe
        detector.draw_face_mesh(frame, face_landmarks)

        # Draw eye landmarks with enhanced visualization (convex hull)
        detector.draw_eye_landmarks(frame, left_eye, right_eye)

        # Detect and draw hand landmarks if hands are present
        # This is optional - hands are only drawn if detected
        hand_results = hand_detector.detect_hands(frame)
        hand_detector.draw_hand_landmarks(frame, hand_results)
        hand_detector.draw_hand_info(frame, hand_results)

        # Draw overlay with fatigue metrics
        draw_overlay(frame, results)

        # Display instructions
        cv2.putText(frame, "Press 'q' to quit | 'r' to reset",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

        # Show the frame
        cv2.imshow('Fatigue Detection System', frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\nShutting down...")
            break
        elif key == ord('r'):
            print("Counters reset!")
            analyzer.reset()

    # Cleanup resources
    cap.release()
    cv2.destroyAllWindows()
    detector.cleanup()
    hand_detector.cleanup()

    print("\nSession Summary:")
    print(f"  Total blinks detected: {analyzer.blink_counter}")
    print("\nThank you for using the Fatigue Detection System!")


if __name__ == "__main__":
    main()
