# Real-Time Visual Fatigue Detection System

## Video Demo

A Python-based computer vision application that detects signs of fatigue by monitoring eye activity in real-time.

## Overview

This project is a real-time computer vision application written in Python that detects signs of visual fatigue by analyzing eye activity through a webcam. It tracks eye landmarks, estimates eye openness, and detects blinks and prolonged eye closure to assess user alertness.

The system runs fully offline and provides real-time visual feedback using OpenCV.

## Features

- Real-time eye tracking using facial landmarks
- Blink detection based on Eye Aspect Ratio (EAR)
- Fatigue detection based on prolonged eye closure
- Visual overlays showing EAR, blink count, and fatigue status
- Optional visualization of full face mesh and hand landmarks
- Fully offline (no external APIs or internet required)

## How It Works

The application uses pre-trained facial landmark detection to locate key points around the eyes. From these points, it calculates the Eye Aspect Ratio (EAR), a geometric measure that reflects whether the eyes are open or closed.

To improve reliability and reduce false positives:

- EAR values are smoothed across multiple frames
- A simple state-based approach ensures blinks are only counted when eye closure is sustained for several frames
- Prolonged eye closure triggers a fatigue warning

All analysis is performed in real time using classical computer vision logic.

## Project Structure

```
real-time-visual-fatigue-detection-system/
├── main.py              # Entry point and video loop
├── detector.py          # Face detection and landmark extraction
├── hand_detector.py     # Hand landmark detection (optional feature)
├── fatigue_analyzer.py  # EAR calculation and fatigue logic
├── config.py            # Configuration constants
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

### Requirements

This project uses MediaPipe, which has specific Python version support requirements:

- Python **3.9, 3.10, or 3.11** are recommended for reliable installation and compatibility.
- Python **3.12+** may not have prebuilt MediaPipe packages available for your system and could fail to install.

Please ensure your virtual environment uses one of the supported Python versions before installing dependencies.

## Installation

1. **Clone or download this project**

2. **Install Python 3.10 (Recomended)** (if not already installed)

   - Download from: https://www.python.org/downloads/

3. Create a virtual environment (recommended)
4. Install the requirements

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

**Install dependencies**

```bash
pip install -r requirements.txt
```

## Usage

**Run the application (with the virtual environment activated)**:

```bash
python main.py
```

**Controls**:

- Press `q` to quit
- Press `r` to reset blink counter
- Press `m` — Toggle camera background (camera / landmarks-only mode)

## Design Decisions

- Computer Vision over custom ML training: The project uses pre-trained landmark detection and applies custom algorithmic logic, keeping the system interpretable and lightweight.
- Offline-first: No network access or external services are required.
- Modular design: Detection, analysis, and visualization are separated for clarity and maintainability.

## Credits

- Eye Aspect Ratio (EAR): Soukupová and Čech (2016)
- MediaPipe: Facial landmark detection
- OpenCV: Real-time computer vision and visualization

## Author

**David Portilla Lara**

**CS50 Introduction to Computer Science**

**Viña del Mar, Chile**

**Github: dportilla**

**EDX: dportilla987897**

**26 December 2025**
