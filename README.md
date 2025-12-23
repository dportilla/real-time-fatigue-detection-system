# Real-Time Visual Fatigue Detection System

**CS50 Final Project** - A Python-based computer vision application that detects signs of fatigue by monitoring eye activity in real-time.

## Overview

This application uses classical computer vision techniques to detect fatigue through webcam monitoring. It calculates the Eye Aspect Ratio (EAR) to track blinks and prolonged eye closure, providing real-time feedback on the user's alertness level.

## Features

- ✅ **Real-time eye tracking** using MediaPipe facial landmarks
- ✅ **Blink detection** with accurate counting
- ✅ **Fatigue detection** based on prolonged eye closure
- ✅ **Full face mesh visualization** - displays all 468 facial landmarks
- ✅ **Enhanced eye landmarks** - with convex hull contours
- ✅ **Hand landmark detection** - optional tracking when hands are visible
- ✅ **Visual overlay** displaying EAR, blink count, and status
- ✅ **Fully offline** - no external APIs or internet required
- ✅ **Classical CV approach** - no deep learning models needed

## Algorithm

The system uses the **Eye Aspect Ratio (EAR)** method:

1. **Face Detection**: MediaPipe detects facial landmarks (468 points total)
2. **Eye Landmark Extraction**: Extract 6 key points for each eye
3. **EAR Calculation**:
   ```
   EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
   ```
   - Open eyes: EAR ≈ 0.3
   - Closed eyes: EAR ≈ 0.1-0.2
4. **Blink Detection**: Track EAR dropping below threshold and rising again
5. **Fatigue Detection**: Eyes closed for extended period (>45 frames)

## Project Structure

```
detector-de-fatiga/
├── main.py              # Entry point and video loop
├── detector.py          # Face detection and landmark extraction
├── hand_detector.py     # Hand landmark detection (optional feature)
├── fatigue_analyzer.py  # EAR calculation and fatigue logic
├── config.py            # Configuration constants
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Installation

1. **Clone or download this project**

2. **Install Python 3.10+** (if not already installed)

   - Download from: https://www.python.org/downloads/
     Note: Python 3.12+ is not compatible with MediaPipe.

3. Create a virtual environment

**From the project root:**

```bash
python -m venv venv
```

**Activate the virtual environment**

**Windows**

```powershell
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

**Verify the Python version:**

```bash
python --version
```

**Install dependencies**

```bash
pip install -r requirements.txt
```

## Usage

1. **Run the application (with the virtual environment activated)**:

   ```bash
   python main.py
   ```

2. **Position yourself** in front of the webcam with good lighting

3. **Monitor the display**:

   - **Face mesh**: 468 facial landmarks shown as subtle gray dots
   - **Eye landmarks**: Highlighted in yellow/green with contour outlines
   - **Hand landmarks**: If hands appear, 21 landmarks per hand are drawn
   - **EAR value**: Current Eye Aspect Ratio (top-left)
   - **Blinks**: Total number of blinks detected
   - **Status**: NORMAL (green) or FATIGUED (red) - top-right
   - **Hand info**: Left/Right hand detection with confidence scores
   - **Visual bar**: Real-time EAR level indicator (bottom)

4. **Controls**:
   - Press `q` to quit
   - Press `r` to reset blink counter

## Configuration

You can adjust sensitivity by modifying values in `config.py`:

- `EAR_THRESHOLD` (default: 0.25): Lower = more sensitive
- `FATIGUE_THRESHOLD_FRAMES` (default: 45): Frames before fatigue alert
- `FRAME_WIDTH/HEIGHT`: Camera resolution (affects performance)

## Design Decisions

### Why MediaPipe over dlib?

- **No external model files**: MediaPipe works out-of-the-box
- **Better performance**: Faster detection on most hardware
- **Maintained**: Active development and updates
- **Cross-platform**: Works consistently across OS

### Why Classical CV over Deep Learning?

- **Interpretable**: EAR formula is understandable and tunable
- **Lightweight**: No GPU required, works on any laptop
- **Fast**: Real-time performance even on modest hardware
- **Educational**: Demonstrates algorithmic thinking (CS50 requirement)

### Modular Architecture

- **Separation of concerns**: Detection, analysis, and display are isolated
- **Testable**: Each module can be tested independently
- **Maintainable**: Easy to modify or extend functionality
- **Reusable**: Components can be used in other projects

## Troubleshooting

**Camera not opening?**

- Ensure no other application is using the webcam
- Check camera permissions in system settings
- Try changing `CAMERA_INDEX` in config.py

**Poor detection accuracy?**

- Ensure good lighting (front-lit, not backlit)
- Position face clearly in frame
- Remove glasses if causing reflection issues
- Adjust `EAR_THRESHOLD` in config.py

**Low FPS / Laggy?**

- Reduce `FRAME_WIDTH` and `FRAME_HEIGHT` in config.py
- Close other resource-intensive applications

## Future Enhancements

- Add yawning detection
- Implement head pose estimation
- Data logging and analytics
- Multi-face support
- Audio alerts for fatigue

## Credits

- **EAR Algorithm**: Soukupová and Čech (2016) - "Real-Time Eye Blink Detection using Facial Landmarks"
- **MediaPipe**: Google's open-source ML framework
- **OpenCV**: Open Source Computer Vision Library

## License

This project is created for educational purposes as a CS50 final project.

---

**Author**: David Portilla Lara
**Course**: CS50 Introduction to Computer Science
**Year**: 2025
