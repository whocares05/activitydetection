import cv2
import time
import math
import numpy as np
import mediapipe as mp

class PersonState:
    def __init__(self, person_id):
        self.person_id = person_id
        self.mobile_active_time = 0.0 # Time in seconds phone is detecting in "using" state
        self.last_seen_time = time.time()
        self.is_using_mobile = False
        self.consecutive_active_frames = 0
        self.phone_box = None # Active phone box associated with this person

    def update(self, is_active, dt):
        self.last_seen_time = time.time()
        if is_active:
            self.mobile_active_time += dt
            self.consecutive_active_frames += 1
        else:
            # Decay the timer if not active, or reset?
            # Requirement: "phone visible for at least 1.5 seconds continuously"
            # Strict interpretation: Continuously means if it drops, reset.
            # Loose interpretation: Accumulate.
            # "Continuously" suggests reset on interruptions (or small buffer).
            # Let's implement a small grace buffer (e.g. 0.5s) before reset to handle flicker.
            # For now, strict reset if not detected seems safer to avoid false positives accumulating.
            # But let's check: "phone is visible for at least 1.5 seconds continuously"
            self.mobile_active_time = max(0, self.mobile_active_time - dt * 2) # Fast decay
            self.consecutive_active_frames = 0
        
        # State transition
        if self.mobile_active_time >= 1.5:
            self.is_using_mobile = True
            # Cap the timer so it doesn't grow infinitely
            self.mobile_active_time = 2.0 
        elif self.mobile_active_time < 0.5: # Hysteresis to turn off
            self.is_using_mobile = False

class MobileUsageLogic:
    def __init__(self):
        # MediaPipe Init
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=4,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=4,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.states = {} # person_id -> PersonState

    def get_closest_box(self, person_box, candidate_boxes, max_dist=1000):
        """
        Finds the closest box from candidates to the person_box.
        Returns closest_box, distance
        """
        px1, py1, px2, py2, *_ = person_box
        p_center = ((px1 + px2) / 2, (py1 + py2) / 2)
        
        closest_box = None
        min_dist = float('inf')
        
        for box in candidate_boxes:
            bx1, by1, bx2, by2, *_ = box
            b_center = ((bx1 + bx2) / 2, (by1 + by2) / 2)
            
            # Simple Euclidean distance between centers
            dist = math.sqrt((p_center[0] - b_center[0])**2 + (p_center[1] - b_center[1])**2)
            
            if dist < min_dist:
                min_dist = dist
                closest_box = box
                
        # Check if reasonably close (e.g., within person's bounding box logic)
        # Actually proper logic is overlap. Phone must be inside or near person rect.
        # But simple distance is a good heuristic for association if strict overlap fails.
        if min_dist > max_dist:
            return None, min_dist
            
        return closest_box, min_dist

    def check_overlap(self, box1, box2, threshold=0):
        # Coordinates
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[:4]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[:4]
        
        # Intersection
        x_left = max(b1_x1, b2_x1)
        y_top = max(b1_y1, b2_y1)
        x_right = min(b1_x2, b2_x2)
        y_bottom = min(b1_y2, b2_y2)
        
        if x_right < x_left or y_bottom < y_top:
            return False
            
        return True

    def process(self, frame, tracked_persons, phones, dt):
        """
        Main logic processing.
        frame: BGR image
        tracked_persons: List of [x1, y1, x2, y2, id, conf]
        phones: List of [x1, y1, x2, y2, conf]
        dt: Time delta in seconds
        
        Returns: Dict {person_id: PersonState}
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # 1. MediaPipe Inference (Run on full frame for simplicity, or crop for speed)
        # To handle multiple people, full frame is easier but slower. 
        # Given "Real-time performance", we should try to optimize, but let's stick to correctness first.
        hand_results = self.hands.process(rgb_frame)
        face_results = self.face_mesh.process(rgb_frame)
        
        hand_landmarks = hand_results.multi_hand_landmarks if hand_results.multi_hand_landmarks else []
        face_landmarks = face_results.multi_face_landmarks if face_results.multi_face_landmarks else []
        
        # Convert landmarks to boxes for checking overlap with PHONE
        hand_boxes = []
        for hl in hand_landmarks:
            x_min, y_min = w, h
            x_max, y_max = 0, 0
            for lm in hl.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, cx)
                y_min = min(y_min, cy)
                x_max = max(x_max, cx)
                y_max = max(y_max, cy)
            # Add padding
            pad = 20
            hand_boxes.append([max(0, x_min-pad), max(0, y_min-pad), min(w, x_max+pad), min(h, y_max+pad)])
            
        face_boxes = []
        for fl in face_landmarks:
            # Face ROI
            x_min, y_min = w, h
            x_max, y_max = 0, 0
            for lm in fl.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, cx)
                y_min = min(y_min, cy)
                x_max = max(x_max, cx)
                y_max = max(y_max, cy)
            face_boxes.append([x_min, y_min, x_max, y_max])

        # 2. Update States
        active_person_ids = []
        
        for person in tracked_persons:
            p_box = person[:4]
            p_id = int(person[4])
            active_person_ids.append(p_id)
            
            if p_id not in self.states:
                self.states[p_id] = PersonState(p_id)
            
            state = self.states[p_id]
            
            # A. Find closest phone to this person
            # We enforce that the phone must be WITHIN or VERY CLOSE to the person bbox to be theirs
            # Simplistic association: greedy closest
            closest_phone, dist = self.get_closest_box(p_box, phones)
            
            is_mobile_active_frame = False
            state.phone_box = None
            
            if closest_phone:
                # Check 1: Is phone roughly belonging to this person?
                # Distance should be small relative to person size or strictly overlapping
                # Let's say center distance < person_width / 2
                p_w = p_box[2] - p_box[0]
                if dist < p_w * 0.8: # Generous match
                    state.phone_box = closest_phone
                    
                    # Check 2: Is detecting "using" conditions?
                    # - Phone overlaps Hand OR
                    # - Phone overlaps Face (or close to value)
                    
                    phone_in_hand = False
                    phone_near_face = False
                    
                    for hbox in hand_boxes:
                        if self.check_overlap(closest_phone, hbox):
                            phone_in_hand = True
                            break
                            
                    for fbox in face_boxes:
                        if self.check_overlap(closest_phone, fbox):
                            phone_near_face = True
                            break
                            
                    if phone_in_hand or phone_near_face:
                        is_mobile_active_frame = True
            
            state.update(is_mobile_active_frame, dt)
            
        # Cleanup old states
        current_time = time.time()
        to_remove = []
        for pid, st in self.states.items():
            if current_time - st.last_seen_time > 5.0: # Remove after 5 seconds of disappearance
                to_remove.append(pid)
        for pid in to_remove:
            del self.states[pid]
            
        return self.states
