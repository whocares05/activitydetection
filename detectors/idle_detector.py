import cv2
import numpy as np
import time
from utils.geometry_utils import get_head_pose, calculate_distance

class IdleDetector:
    def __init__(self, use_ml_model=False):
        """
        Initializes the Idle vs Working Detector.
        
        Args:
            use_ml_model (bool): If True, will attempt to use trained ML classifier.
                                 Otherwise uses rule-based logic.
        """
        # Thresholds
        self.SCREEN_YAW_THRESHOLD = 20  # Degrees +/- for looking at screen
        self.SCREEN_PITCH_THRESHOLD = 20 # Degrees +/- for looking at screen
        
        self.HAND_MOTION_THRESHOLD = 0.005 # Normalized movement distance to consider "active"
        self.ENGAGED_BODY_ANGLE = 15 # Degrees leaning forward
        
        # State tracking for temporal analysis
        self.history_window = 10 # Frames to track consistency
        self.prev_hand_landmarks = None
        self.state_history = []
        
        # ML Model (Placeholder)
        self.use_ml_model = use_ml_model
        self.classifier = None 
        # if use_ml_model:
        #     self.load_model()

    def load_model(self):
        # Placeholder for loading RandomForest/XGBoost model
        # self.classifier = joblib.load('idle_working_classifier.pkl')
        pass

    def calculate_hand_motion(self, current_landmarks):
        """Calculates average movement of hand landmarks between frames."""
        if not current_landmarks or self.prev_hand_landmarks is None:
            self.prev_hand_landmarks = current_landmarks
            return 0.0
            
        motion = 0.0
        # Simple comparison of wrist (0) and index tip (8)
        # Handle multiple hands? Just average the movement of all detected hands usually.
        # Ideally track hands by ID, but simplified: average shift of centroids.
        
        # Taking the first hand for simplicity of demonstration
        curr_wrist = current_landmarks[0].landmark[0]
        prev_wrist = self.prev_hand_landmarks[0].landmark[0]
        
        dist = np.sqrt((curr_wrist.x - prev_wrist.x)**2 + (curr_wrist.y - prev_wrist.y)**2)
        
        self.prev_hand_landmarks = current_landmarks
        return dist

    def analyze_posture(self, pose_landmarks):
        """
        Analyzes body posture using MediaPipe Pose.
        Returns: 'Leaning Forward', 'Reclined', or 'Upright'
        """
        if not pose_landmarks:
            return "Unknown"
            
        # Landmarks: 11 (Left Shoulder), 12 (Right Shoulder), 23 (Left Hip), 24 (Right Hip)
        # 0 (Nose)
        lm = pose_landmarks.landmark
        
        # 1. Check vertical alignment of Nose relative to Shoulders/Hips (Leaning forward)
        # Z-coordinate is depth (negative is closer to camera).
        # Shoulders Z vs Hips Z.
        
        # Simple 2D approach:
        # If Nose Y is significantly lower than expected relative to shoulders? No.
        # Leaning forward usually means the head is closer to the camera (more negative Z) than hips.
        
        # Average Shoulder Z
        shoulder_z = (lm[11].z + lm[12].z) / 2
        # Average Hip Z
        hip_z = (lm[23].z + lm[24].z) / 2
        
        # If Shoulder Z is significantly less than Hip Z, they are leaning forward towards camera.
        # (Assuming camera is in front)
        
        z_diff = shoulder_z - hip_z 
        
        if z_diff < -0.1: # Threshold found empirically
            return "Leaning Forward"
        elif z_diff > 0.1:
            return "Reclined"
            
        return "Upright"

    def detect(self, face_landmarks_list, hand_landmarks_list, pose_landmarks, image_shape, other_signals=None):
        """
        Main detection loop.
        
        Args:
            face_landmarks_list: List of MultiFaceLandmarks from MediaPipe
            hand_landmarks_list: List of MultiHandLandmarks
            pose_landmarks: Single PoseLandmarks (MediaPipe Pose usually Single Person)
            image_shape: (H, W)
            other_signals: Dict containing 'is_phone_detected', 'is_talking', etc.
            
        Returns:
            status (str): "WORKING" or "IDLE"
            confidence (float): 0.0 to 1.0
            details (dict): Debug info
        """
        h, w = image_shape
        
        # Default Features
        features = {
            "gaze_on_screen": False,
            "hand_movement_active": False,
            "hands_present": False,
            "posture": "Unknown",
            "phone_detected": other_signals.get("is_phone_detected", False) if other_signals else False,
            "talking": other_signals.get("is_talking", False) if other_signals else False
        }
        
        # 1. Gaze / Head Pose Analysis
        if face_landmarks_list:
            # Assume primary person is the first face for single-person setup logic
            # Or closest face to center.
            # Using first detected face:
            face_lm = face_landmarks_list[0]
            
            # Convert to list of (x,y) for geometry_utils
            face_pts = [(lm.x * w, lm.y * h) for lm in face_lm.landmark]
            
            pitch, yaw, roll = get_head_pose(face_pts, w, h)
            
            features["head_pitch"] = pitch
            features["head_yaw"] = yaw
            features["head_roll"] = roll
            
            # Logic: Gaze likely on screen if Yaw/Pitch small
            if abs(pitch) < self.SCREEN_PITCH_THRESHOLD and abs(yaw) < self.SCREEN_YAW_THRESHOLD:
                features["gaze_on_screen"] = True
                
        # 2. Hand Activity Analysis
        if hand_landmarks_list:
            features["hands_present"] = True
            motion = self.calculate_hand_motion(hand_landmarks_list)
            features["hand_motion_intensity"] = motion
            
            if motion > self.HAND_MOTION_THRESHOLD:
                features["hand_movement_active"] = True
        else:
            self.prev_hand_landmarks = None # Reset
            
        # 3. Posture Analysis
        if pose_landmarks:
            features["posture"] = self.analyze_posture(pose_landmarks)
            
        # --- DECISION LOGIC ---
        
        status = "IDLE"
        score = 0.5
        
        if self.use_ml_model and self.classifier:
            # Prepare feature vector for ML
            # vector = [yaw, pitch, roll, motion, 1 if phone else 0, ...]
            # status = self.classifier.predict([vector])
            pass
        else:
            # Rule-Based Baseline
            
            # Rule 1: Phone Usage -> IDLE
            if features["phone_detected"]:
                status = "IDLE"
                score = 0.9
            
            # Rule 2: Working conditions
            elif features["gaze_on_screen"]:
                # Looking at screen...
                
                if features["hands_present"]:
                    if features["hand_movement_active"]:
                        # Looking at screen + Moving Hands (Typing/Mouse) -> WORKING
                        status = "WORKING"
                        score = 0.85
                    else:
                        # Looking at screen + Hands Static -> Reading?
                        # If posture is Leaning Forward, likely WORKING (Reading intently)
                        if features["posture"] == "Leaning Forward":
                            status = "WORKING"
                            score = 0.7
                        else:
                            # Hands static, posture normal -> Maybe Reading, Maybe Idle
                            # Bias towards Working if Gaze is very steady (add temporal check strictly)
                            status = "WORKING" # Assume reading
                            score = 0.6
                else:
                    # Looking at screen, No hands visible
                    # Could be reading without hands
                    if features["posture"] == "Leaning Forward":
                         status = "WORKING"
                         score = 0.65
                    else:
                        status = "WORKING" # Weak working (Reading/Watching)
                        score = 0.55
            
            # Rule 3: Not looking at screen -> IDLE (unless glancing at notes? hard case)
            else:
                status = "IDLE"
                score = 0.7
                
            # If Talking (Gupshup) -> IDLE (usually distraction in office context)
            if features["talking"]:
                status = "IDLE" # Or "COLLABORATING" but binary request says Idle/Working
                score = 0.8
                
        # Temporal Smoothing
        self.state_history.append(status)
        if len(self.state_history) > self.history_window:
            self.state_history.pop(0)
            
        # Majority Vote
        working_count = self.state_history.count("WORKING")
        if working_count > len(self.state_history) / 2:
            final_status = "WORKING"
        else:
            final_status = "IDLE"
            
        return final_status, score, features
