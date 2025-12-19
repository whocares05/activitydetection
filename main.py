import cv2
import time
import numpy as np
from ultralytics import YOLO
import mediapipe as mp

from detectors import MobileUsageDetector, GupShupDetector, SleepingDetector, IdleDetector
from utils.tracking import CentroidTracker
from utils.drawing_utils import draw_activity, draw_bbox, draw_landmarks

import argparse
import tkinter as tk
from tkinter import filedialog
import sys
from utils.video_stream import WebcamVideoStream
from utils.activity_monitor import ActivityMonitor

def select_video_file():
    root = tk.Tk()
    root.withdraw() # Hide main window
    file_path = filedialog.askopenfilename(
        title="Select Video File",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
    )
    root.destroy()
    return file_path

def show_selection_dialog():
    """Shows a dialog to choose between Camera and File."""
    root = tk.Tk()
    root.title("Select Input Source")
    root.geometry("300x150")
    
    choice = {"value": None}
    
    def on_camera():
        choice["value"] = "0"
        root.destroy()
        
    def on_file():
        root.destroy() # Close this window first
        # We need to call file picker. 
        # Note: calling filedialog after destroy might be tricky if root is gone.
        # So we return a flag.
        choice["value"] = "file"

    tk.Label(root, text="Choose Video Source", font=("Arial", 12)).pack(pady=20)
    
    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)
    
    tk.Button(btn_frame, text="Use Camera", command=on_camera, width=12).pack(side=tk.LEFT, padx=10)
    tk.Button(btn_frame, text="Upload Video", command=on_file, width=12).pack(side=tk.LEFT, padx=10)
    
    root.mainloop()
    return choice["value"]

def main():
    # Parse Arguments
    parser = argparse.ArgumentParser(description="Activity Detector System")
    parser.add_argument("--source", type=str, default=None, help="Video source: '0' for webcam, 'upload' for file picker, or path to video file")
    parser.add_argument("--skip-frames", type=int, default=1, help="Process every Nth frame for speed")
    args = parser.parse_args()

    # Determine source type
    video_source = args.source
    
    # If no source provided, ask user via GUI
    if video_source is None:
        user_choice = show_selection_dialog()
        if user_choice == "file":
             video_source = "upload"
        elif user_choice == "0":
             video_source = "0"
        else:
             print("No selection made. Exiting.")
             return
    
    if video_source.lower() in ["upload", "file", "pick"]:
        print("Waiting for file selection...")
        selected_file = select_video_file()
        if not selected_file:
            print("No file selected. Exiting.")
            return
        video_source = selected_file
        
    elif video_source.isdigit():
        video_source = int(video_source)

    # 1. Initialize Models
    print("Initializing Models...")
    try:
        yolo_model = YOLO("yolov8n.pt") # Using nano for speed
    except Exception as e:
        print(f"Error loading YOLO: {e}")
        return

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=4, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=5, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    # 2. Initialize Detectors
    tracker = CentroidTracker() # Shared tracker if needed or separate
    
    sleep_tracker = CentroidTracker(max_disappeared=10)
    gupshup_tracker = CentroidTracker(max_disappeared=10)
    
    mobile_detector = MobileUsageDetector()
    gupshup_detector = GupShupDetector(gupshup_tracker)
    sleep_detector = SleepingDetector(sleep_tracker)
    idle_detector = IdleDetector()
    
    # Initialize Activity Monitor with user thresholds
    thresholds = {
        "Mobile Usage": 60.0,    # 1 minute
        "GupShup": 300.0,        # 5 minutes
        "Sleeping": 120.0,       # 2 minutes
        "WORKING": 0.0,          # Immediate? Or keep logic local. Idle/Working usually immediate status? 
                                 # User said "idle sitting after 3 minutes".
        "IDLE": 180.0            # 3 minutes
    }
    monitor = ActivityMonitor(thresholds, grace_period=10.0)

    # 3. Open Video
    print(f"Opening video source: {video_source}")
    # Use Threaded Stream
    # Note: WebcamVideoStream handles both int(0) and str(file)
    stream = WebcamVideoStream(video_source).start()
    
    print("Starting Activity Detection... Press 'q' to exit.")
    
    last_yolo = None
    last_hands = []
    last_faces = []
    last_pose = None
    frame_count = 0
    
    while True:
        frame = stream.read()
        if frame is None:
            if stream.stopped:
                 break
            time.sleep(0.01)
            continue
            
        h, w = frame.shape[:2]
        timestamp = time.time()
        
        # Preprocess
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # --- OPTIMIZED INFERENCE ---
        # Run ML only on every 2nd frame. Reuse results for the skipped frame.
        if frame_count % 2 == 0:
            # Run Inference
            yolo_results = yolo_model(frame, conf=0.15, verbose=False)[0]
            
            # MediaPipe
            hand_results = hands.process(rgb_frame)
            face_results = face_mesh.process(rgb_frame)
            pose_results = pose.process(rgb_frame)
            
            hand_landmarks = hand_results.multi_hand_landmarks if hand_results.multi_hand_landmarks else []
            face_landmarks = face_results.multi_face_landmarks if face_results.multi_face_landmarks else []
            pose_landmarks = pose_results.pose_landmarks
            
            # Cache results
            last_yolo = yolo_results
            last_hands = hand_landmarks
            last_faces = face_landmarks
            last_pose = pose_landmarks
        
        else:
            # Use cached results
            if last_yolo is None: # First frame safety
                 yolo_results = yolo_model(frame, conf=0.15, verbose=False)[0]
                 hand_results = hands.process(rgb_frame)
                 face_results = face_mesh.process(rgb_frame)
                 pose_results = pose.process(rgb_frame)
                 last_yolo = yolo_results
                 last_hands = hand_results.multi_hand_landmarks if hand_results.multi_hand_landmarks else []
                 last_faces = face_results.multi_face_landmarks if face_results.multi_face_landmarks else []
                 last_pose = pose_results.pose_landmarks
                 
                 hand_landmarks = last_hands
                 face_landmarks = last_faces
                 pose_landmarks = last_pose
            else:
                yolo_results = last_yolo
                hand_landmarks = last_hands
                face_landmarks = last_faces
                pose_landmarks = last_pose
                
        frame_count += 1
        
        # Run Detectors
        # Priority: Sleeping > Mobile > GupShup > Idle
        
        current_activity = "Idle"
        activity_color = (100, 100, 100)
        activity_info = ""
        
        # 1. Check Sleeping
        is_sleeping, sleep_info = sleep_detector.detect(face_landmarks, (h, w), timestamp)
        
        # 2. Check Mobile (Multi-Person)
        is_mobile_detected, active_mobile_people = mobile_detector.detect(yolo_results, hand_landmarks, face_landmarks, (h, w))
        
        # 3. Check GupShup
        is_gupshup, gupshup_info = gupshup_detector.detect(face_landmarks, (h, w))
        
        # 4. Check Idle vs Working (Master Logic)
        other_signals = {
            "is_sleeping": is_sleeping,
            "is_phone_detected": is_mobile_detected,
            "is_talking": is_gupshup
        }
        
        work_status, work_score, work_features = idle_detector.detect(
            face_landmarks, 
            hand_landmarks, 
            pose_landmarks, 
            (h, w), 
            other_signals
        )

        # --- VISUALIZATION MASTER LOOP ---
        
        # We need to aggregate status per person for the monitor
        # Since YOLO gives us all persons, let's simplify:
        # We process 'Global' activities (GupShup) and 'Per Person' (Mobile, Idle/Work, Sleep).
        # Currently the detectors are mixed.
        # Mobile: Returns list of active people (by box geometry).
        # Sleep: Returns dict of ID -> duration (tracking based).
        # GupShup: Global boolean.
        
        # Let's map everything to YOLO objects for consistent UI?
        # Or just used the Monitor to gate the global flags?
        
        # 1. Update Monitor for Global/Mixed signals
        # NOTE: For simplicity in this non-tracking-heavy pipeline, we assume:
        # - GupShup is global.
        # - Mobile is per person, but we can track "At least one person using mobile".
        # - Sleep is per person.
        
        # Actually proper way: map to Person IDs. 
        # But we don't have a unified Person ID system bridging YOLO and MediaPipe perfectly here yet.
        # So we will use the Monitor with generic keys for Global events, 
        # and maybe "Person_X" for tracked ones if we can.
        
        # User request: "Start counting for each activity".
        # Let's do Global Counts for the UI Alerts first.
        
        # A. Update GupShup
        gs_dur, gs_conf = monitor.update("Global", "GupShup", is_gupshup, timestamp)
        
        # B. Update Mobile (Any)
        # We'll track if ANYONE is on mobile for the global alert
        mob_dur, mob_conf = monitor.update("Global", "Mobile Usage", is_mobile_detected, timestamp)
        
        # C. Update Sleeping (Any)
        slp_dur, slp_conf = monitor.update("Global", "Sleeping", is_sleeping, timestamp)
        
        # D. Update Idle/Working (Global Majority)
        # Using work_status from IdleDetector (which is a majority vote of frame history)
        # Now we apply long-term threshold (3 mins).
        is_idle_now = (work_status == "IDLE") and (not is_mobile_detected) and (not is_sleeping)
        # Note: If is_mobile, logic.py says IDLE. But here we separate them for "Idle Sitting" count.
        # User said "Idle Sitting after 3 mins". 
        
        idle_dur, idle_conf = monitor.update("Global", "IDLE", is_idle_now, timestamp)
        
        
        # Draw Global Alerts (Gated by Monitor)
        y_ui = 30
        
        # Helper to draw progress bar
        def draw_progress(name, duration, thresh, color, y):
            if duration > 1.0 and duration < thresh:
                # Draw bar
                bar_w = 200
                fill = int((duration / thresh) * bar_w)
                cv2.rectangle(frame, (10, y), (10 + bar_w, y + 20), (50, 50, 50), -1)
                cv2.rectangle(frame, (10, y), (10 + fill, y + 20), color, -1)
                cv2.putText(frame, f"{name}: {int(duration)}s", (220, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                return y + 30
            return y

        # Check CONFIRMED Alerts first
        if gs_conf:
             draw_activity(frame, "GupShup (Confirmed)", (0, 255, 0), f"Dur: {int(gs_dur)}s")
        elif mob_conf:
             draw_activity(frame, "Mobile Usage (Confirmed)", (0, 0, 255), f"Dur: {int(mob_dur)}s")
        elif slp_conf:
             draw_activity(frame, "Sleeping (Confirmed)", (0, 0, 255), f"Dur: {int(slp_dur)}s")
        elif idle_conf:
             draw_activity(frame, "Idle Sitting (Confirmed)", (100, 100, 100), f"Dur: {int(idle_dur)}s")
        else:
            # Show "System Active" or "Working"
            if work_status == "WORKING":
                 cv2.putText(frame, "STATUS: WORKING", (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                 cv2.putText(frame, "STATUS: MONITORING...", (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Draw Progress Bars for pending alerts
        y_ui = draw_progress("GupShup", gs_dur, thresholds["GupShup"], (0, 255, 0), y_ui)
        y_ui = draw_progress("Mobile", mob_dur, thresholds["Mobile Usage"], (0, 165, 255), y_ui)
        y_ui = draw_progress("Sleep", slp_dur, thresholds["Sleeping"], (0, 0, 255), y_ui)
        y_ui = draw_progress("Idle Sitting", idle_dur, thresholds["IDLE"], (100, 100, 100), y_ui)
            
        # Draw Person-Specific Boxes (Immediate feedback for debug, or also gated?)
        # Let's keep boxes immediate so user knows detection is working, 
        # but the "COUNT/ALERT" is what matters for the report.
        
        # Get all persons from YOLO for drawing
        all_persons = []
        for box in yolo_results.boxes:
            if int(box.cls[0]) == 0: # Person
                all_persons.append(box.xyxy[0].cpu().numpy())
                
        for p_box in all_persons:
            is_using_mobile = False
            for active_p in active_mobile_people:
                if np.array_equal(p_box, active_p["box"]):
                    is_using_mobile = True
                    break
            
            x1, y1, x2, y2 = map(int, p_box)
            
            if is_using_mobile:
                 # Color box orange if pending, red if confirmed?
                 color = (0, 0, 255) if mob_conf else (0, 165, 255)
                 draw_bbox(frame, [x1, y1, x2, y2], "Mobile", color) 
            else:
                 if work_status == "WORKING":
                     draw_bbox(frame, [x1, y1, x2, y2], "Working", (0, 255, 0))
                 else:
                     draw_bbox(frame, [x1, y1, x2, y2], "Idle", (200, 200, 200))

        # Draw Phones for debug
        pass
        
        # Draw Binary Status Separate Overlay
        # cv2.putText(frame, f"SYSTEM STATUS: {work_status}", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw Gaze Debug
        if "head_pitch" in work_features:
            p, y, r = work_features["head_pitch"], work_features["head_yaw"], work_features["head_roll"]
            cv2.putText(frame, f"Gaze: P{int(p)} Y{int(y)}", (w - 150, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        cv2.imshow("Activity Detector", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    stream.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
