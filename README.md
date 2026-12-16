# Trotro Passenger Entry and Exit Counter

A computer vision-based passenger counting system designed to
monitor passengers entering and exiting a trotro through a
designated doorway.

Developed as a Computer Vision and Embedded Systems project
at Ghana Communication Technology University (GCTU).

## Project Objectives

- Automatically detect and track passengers.
- Determine passenger entry and exit directions.
- Maintain the current passenger occupancy.
- Reduce false counting using a Region of Interest (ROI).
- Evaluate cumulative counting errors on unseen videos.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Programming language |
| OpenCV | Video processing |
| YOLO26n | Person detection |
| ByteTrack | Multi-object tracking |
| PyTorch | Deep learning inference |
| JSON | Calibration storage |

## Features

- Automatic passenger detection
- Persistent passenger tracking
- Interactive doorway selection
- Automatic counting line generation
- Entry and exit counting
- Passenger occupancy display
- Automatic calibration storage
- Video replay
- Pause and resume
- Manual recalibration

## System Architecture

```mermaid
flowchart TD
    A[Input Video] --> B[OpenCV Frame Extraction]
    B --> C[YOLO Person Detection]
    C --> D[ByteTrack Tracking]
    D --> E[ROI Filtering]
    E --> F[Two-Line Crossing Algorithm]
    F --> G[Passenger Counting]
    G --> H[Occupancy Display]
```

## Installation

Ensure Python and Git are installed.

The development environment uses Python 3.14.4.

### 1. Open the project directory

Open the cloned repository in VS Code.

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Prepare the input video

Place the testing video in your Downloads folder and rename it:

```text
bus_input.mp4
```

### 6. Run the application

```powershell
python lesson3full.py
```

An internet connection may be required during the first run
to download the pretrained YOLO model.

## Calibration

1. Draw a rectangle around the doorway and crossing path.
2. Press Enter to confirm.
3. The system automatically generates two counting lines.
4. Calibration coordinates are saved in config.json.

The current implementation assumes passengers enter from
right to left in the video.

## Keyboard Controls

| Key | Function |
|---|---|
| C | Recalibrate doorway |
| R | Restart video |
| Space | Pause or resume |
| Q | Quit |

## Counting Logic

- Outside → Doorway → Inside = Entry
- Inside → Doorway → Outside = Exit
- Outside → Doorway → Outside = No count

## Occupancy Calculation

Occupancy = Initial Passengers + Entries - Exits

## Planned Improvements

- ESP32 integration
- OLED passenger count display
- Physical reset button
- Passenger activity logging
- Live camera integration
- Accuracy evaluation on held-out videos

## Project Team

The Dansos

## Institution

Ghana Communication Technology University

Department of Computer Engineering

Academic Year: 2026/2027