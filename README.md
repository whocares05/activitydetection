# Real-time Activity Detection System

This system detects Mobile Usage, GupShup (Group Talking), and Sleeping in real-time.

## Installation

1.  **Activate your environment** (if not already active):
    ```powershell
    .\env\Scripts\activate
    ```

2.  **Install Dependencies**:
    ```powershell
    pip install -r requirements.txt
    ```

## Running the System

Execute the main script:
```powershell
python main.py
```

## Features

-   **Mobile Usage**: Detects phone in hand + head looking down.
-   **GupShup**: Detects 3+ people facing each other + talking.
-   **Sleeping**: Detects eyes closed for >10s.
-   **Priority**: Sleeping > Mobile > GupShup > Idle.

## Project Structure

-   `main.py`: Entry point.
-   `detectors/`: Contains specific logic for each activity.
-   `utils/`: Geometry, tracking, and drawing utilities.
-   `requirements.txt`: Dependencies.
