from utils.geometry_utils import calculate_ear, calculate_distance
import time

class SleepingDetector:
    def __init__(self, tracker):
        self.tracker = tracker
        self.ear_threshold = 0.25 # Eyes closed threshold
        self.closed_duration_threshold = 10.0 # Seconds
        self.blink_count_threshold = 2 # Max blinks allowed in window
        
    def detect(self, face_landmarks_list, image_shape, timestamp):
        """
        Detects Sleeping.
        timestamp: Current time in seconds.
        Returns: True/False, info_dict
        """
        h_img, w_img = image_shape[:2]
        sleeping_detected = False
        sleeping_info = {}
        
        if not face_landmarks_list:
            return False, {}
            
        # 1. Update Tracker
        # (Assuming GupShupDetector or Main loop updates tracker once per frame. 
        # Ideally, main loop updates tracker centrally, or we re-update here if not shared.
        # But tracker logic relies on matching. If we re-run update, we risk duplicate IDs if rects drift slightly?
        # NO, trackers are usually updated once per frame with "all" detections.
        # So Main should update tracker. The detectors should just query it using spatial matching 
        # or Main passes the Matched ID objects to detectors.
        # But here detectors take "raw landmarks".
        
        # To avoid double-tracking update issues, let's assume Main.py handles tracking update?
        # Or simpler: Each detector runs independently. GupShup updates its internal tracker.
        # SleepDetector updates its internal tracker.
        # THIS IS BETTER for modularity. They don't share IDs.
        
        rects = []
        faces_data = [] # Store (rect, landmarks, pixels)
        
        for fl in face_landmarks_list:
            x_min, y_min = w_img, h_img
            x_max, y_max = 0, 0
            pixels = []
            for lm in fl.landmark:
                cx, cy = int(lm.x * w_img), int(lm.y * h_img)
                pixels.append((cx, cy))
                x_min = min(x_min, cx)
                y_min = min(y_min, cy)
                x_max = max(x_max, cx)
                y_max = max(y_max, cy)
            rects.append((x_min, y_min, x_max, y_max))
            faces_data.append({"rect": (x_min, y_min, x_max, y_max), "pixels": pixels})
            
        objects = self.tracker.update(rects)
        
        id_to_idx = {}
        for obj_id, centroid in objects.items():
            cx, cy = centroid
            min_dist = 9999
            best_idx = -1
            for idx, data in enumerate(faces_data):
                rx1, ry1, rx2, ry2 = data["rect"]
                rcx, rcy = (rx1+rx2)/2, (ry1+ry2)/2
                dist = calculate_distance((cx, cy), (rcx, rcy))
                if dist < 50:
                    if dist < min_dist:
                        min_dist = dist
                        best_idx = idx
            if best_idx != -1:
                id_to_idx[obj_id] = best_idx
                
        # 2. Check State
        for obj_id, idx in id_to_idx.items():
            pixels = faces_data[idx]["pixels"]
            
            # Left Eye: 33, 160, 158, 133, 153, 144
            # Right Eye: 362, 385, 387, 263, 373, 380
            # Indices for 468 landmarks:
            # Left: [33, 160, 158, 133, 153, 144]
            # Right: [362, 385, 387, 263, 373, 380]
            
            left_eye_indices = [33, 160, 158, 133, 153, 144]
            right_eye_indices = [362, 385, 387, 263, 373, 380]
            
            left_eye = [pixels[i] for i in left_eye_indices]
            right_eye = [pixels[i] for i in right_eye_indices]
            
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            
            state = self.tracker.state_data[obj_id]
            
            # Initialize state
            if "start_close_time" not in state:
                state["start_close_time"] = None
                state["blink_timestamps"] = []
                state["is_closed"] = False
            
            # Check closed
            if avg_ear < self.ear_threshold:
                if not state["is_closed"]:
                    state["is_closed"] = True
                    # Just closed
                    if state["start_close_time"] is None:
                        state["start_close_time"] = timestamp
                    
                    # Record blink (transition open -> close)
                    # We usually count blink on re-opening or just closing event.
                    state["blink_timestamps"].append(timestamp)
            else:
                state["is_closed"] = False
                state["start_close_time"] = None # Reset timer if eyes open
                
            # Clean old blinks
            state["blink_timestamps"] = [t for t in state["blink_timestamps"] if timestamp - t < self.closed_duration_threshold]
            
            # Rule: Eyes closed continuously for > 10s
            duration = 0
            if state["is_closed"] and state["start_close_time"] is not None:
                duration = timestamp - state["start_close_time"]
            
            blink_count = len(state["blink_timestamps"])
            
            # Condition: Duration > 10s AND Blinks < 2 in that window (Wait, if eyes are closed for 10s continuously, current blink count implies transitions. If closed continuously, blink count shouldn't increase?)
            # "Blink count within 10 seconds is < 2"
            # If eyes are closed continuously, blink count IS 0 (or 1 at start). So < 2 is satisfied.
            # So mainly check duration.
            
            if duration > self.closed_duration_threshold and blink_count < self.blink_count_threshold:
                sleeping_detected = True
                sleeping_info[obj_id] = duration
                
        if sleeping_detected:
            return True, sleeping_info
            
        return False, {}
