# Idle vs Working Detection System Architecture

## 1. System Overview

The system is a real-time computer vision pipeline that processes video frames to classify the user's state as either **IDLE** or **WORKING**. It fuses multimodal signals (Gaze, Body Pose, Hand Activity, Object Interaction) to make a robust decision.

## 2. Core Components

### A. Person & Object Detection (YOLO)
- **Role**: Detects broad context objects (Cell Phones) and tracks presence.
- **Why**: Essential for identifying "Phone Usage" which overrides other working signals to classify as IDLE.

### B. Face & Gaze Analysis (MediaPipe Face Mesh)
- **Role**: Extracts 468 facial landmarks.
- **Derived Features**: 
  - **Head Pose (Yaw, Pitch, Roll)**: Calculated using PnP algorithm on 6 key landmarks (Nose, Chin, Eyes, Mouth).
  - **Gaze Direction**: Approximated from Head Pose. If Pitch/Yaw are within ±20 degrees, the user is looking at the screen.

### C. Hand Activity (MediaPipe Hands)
- **Role**: Tracks hand presence and movement.
- **Derived Features**:
  - **Motion Intensity**: Euclidean distance of wrist keypoints between frames.
  - **Typing Detection**: High-frequency micro-movements in the lower central region.

### D. Body Posture (MediaPipe Pose)
- **Role**: Analyzes the skeleton of the upper body.
- **Derived Features**:
  - **Engagement (Leaning Forward)**: Comparison of depth (Z-coordinates) between Shoulders and Hips. If Shoulders are significantly closer to the camera than Hips, the user is engaged.

## 3. Decision Logic

The system prioritizes clear "Idle" signals (Phone, Sleep) over complex "Working" inference.

### Priority Waterfall:
1.  **Sleeping** (Eyes closed > threshold) → **IDLE (Sleeping)**
2.  **Phone Usage** (Phone detected near hands/face) → **IDLE (Mobile)**
3.  **Conversation** (Multiple faces, mouth moving) → **IDLE (GupShup)**
4.  **Work/Idle Analysis** (Default State) → **WORKING / IDLE**

### Work vs Idle Logic (Rule-Based):
*   **WORKING conditions (High Confidence)**:
    *   Gaze is on Screen (Yaw < 20°, Pitch < 20°)
    *   AND Hands are Moving (Typing) or Posture is "Leaning Forward".
*   **WORKING conditions (Low Confidence)**:
    *   Gaze is on Screen typically implies work (Reading).
*   **IDLE conditions**:
    *   Gaze Away (> 20°)
    *   OR Phone Detected
    *   OR Reclined Posture with no hand activity.

## 4. Thresholds & Parameters

| Parameter | Value | Explanation |
| :--- | :--- | :--- |
| `SCREEN_YAW_THRESHOLD` | ±20° | Range of head rotation considered "Looking at Monitor". |
| `SCREEN_PITCH_THRESHOLD` | ±20° | Range of head tilt considered "Looking at Monitor". |
| `HAND_MOTION_THRESHOLD` | 0.005 | Normalized pixel distance threshold to distinguish typing from resting hands. |
| `HISTORY_WINDOW` | 10 frames | Number of frames used for temporal smoothing (prevents flickering). |
| `POSTURE_Z_DIFF` | 0.1 | Depth difference between shoulders and hips to detect leaning. |

## 5. Future ML Improvements
The current implementation includes hooks for an ML-based Classifier (`RandomForest` or `XGBoost`).
- **Feature Vector**: `[head_pitch, head_yaw, hand_speed, shoulder_hip_z_diff, phone_flag]`
- **Training**: Collect a dataset of ~1000 frames labeled 0/1, train using the provided `train_classifier.py` script.
- **Advantages**: The ML model can learn subtle combinations (e.g., "Looking slightly down + Hands static" might be 'Reading Papers' which rules might miss).
