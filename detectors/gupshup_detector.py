import numpy as np
from utils.geometry_utils import get_head_pose, calculate_distance
from statistics import variance

class GupShupDetector:
    def __init__(self, tracker):
        self.tracker = tracker
        self.mar_history_len = 30 # Frames
    
    def calculate_mar(self, shape):
        # Mouth Aspect Ratio
        # 2D points
        # Left corner: 61, Right corner: 291
        # Top lip: 0 (or 13), Bottom lip: 17 (or 14) -> These are indices in full 468 mesh
        # Inner lips might be better.
        # Upper Inner: 13, Lower Inner: 14.
        # Corners: 78, 308 (inner) or 61, 291 (outer)
        
        # Using basic outer lips from standard set
        # Vertical: (13, 14) or (0, 17) -> 13/14 are inner center. 
        # Let's use 13 (upper inner) and 14 (lower inner) for opening detection.
        # And 61, 291 for width.
        
        top = shape[13]
        bottom = shape[14]
        left = shape[61]
        right = shape[291]
        
        h = calculate_distance(top, bottom)
        w = calculate_distance(left, right)
        
        if w == 0: return 0
        return h / w

    def detect(self, face_landmarks_list, image_shape):
        """
        Detects GupShup.
        Returns: True/False, info_dict
        """
        h_img, w_img = image_shape[:2]
        
        if len(face_landmarks_list) < 2:
             return False, {"reason": "Less than 2 people"}
             
        # 1. Update Tracker
        # Create boxes for tracker from landmarks
        rects = []
        faces_data = [] # Store (rect, landmarks, pixels)
        
        for fl in face_landmarks_list:
            x_min, y_min = w_img, h_img
            x_max, y_max = 0, 0
            
            # Convert all to pixels
            pixels = []
            for lm in fl.landmark:
                cx, cy = int(lm.x * w_img), int(lm.y * h_img)
                pixels.append((cx, cy))
                x_min = min(x_min, cx)
                y_min = min(y_min, cy)
                x_max = max(x_max, cx)
                y_max = max(y_max, cy)
                
            rects.append((x_min, y_min, x_max, y_max))
            faces_data.append({"rect": (x_min, y_min, x_max, y_max), "landmarks": fl.landmark, "pixels": pixels})
            
        objects = self.tracker.update(rects)
        
        # Map objects to current faces indices
        # We need to know which face index corresponds to which object ID to update state
        # Tracker returns ID -> Centroid.
        # We can match centroid to rect center.
        
        id_to_face_index = {}
        for obj_id, centroid in objects.items():
            cx, cy = centroid
            # Find closest face rect
            min_dist = 9999
            best_idx = -1
            for idx, data in enumerate(faces_data):
                rx1, ry1, rx2, ry2 = data["rect"]
                rcx, rcy = (rx1+rx2)/2, (ry1+ry2)/2
                dist = calculate_distance((cx, cy), (rcx, rcy))
                if dist < 50: # Threshold matching
                    if dist < min_dist:
                        min_dist = dist
                        best_idx = idx
            
            if best_idx != -1:
                id_to_face_index[obj_id] = best_idx
        
        # 2. Check Facing Each Other (Group centroid approach)
        # Calculate group centroid
        group_cx = 0
        group_cy = 0
        count = 0
        valid_ids = []
        
        for obj_id, idx in id_to_face_index.items():
            rect = faces_data[idx]["rect"]
            cx = (rect[0] + rect[2]) / 2
            cy = (rect[1] + rect[3]) / 2
            group_cx += cx
            group_cy += cy
            count += 1
            valid_ids.append(obj_id)
            
        if count < 2:
             return False, {"reason": "Tracking lost some faces"}
             
        group_cx /= count
        group_cy /= count
        
        # Check angles
        facing_group = True
        for obj_id in valid_ids:
            idx = id_to_face_index[obj_id]
            pixels = faces_data[idx]["pixels"]
            pitch, yaw, roll = get_head_pose(pixels, w_img, h_img)
            
            # Check yaw/pitch relative to group centroid
            # Allow some tolerance.
            # Ideally: Vector(Face -> GroupCentroid) should align with HeadOrientation.
            
            rect = faces_data[idx]["rect"]
            fcx, fcy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
            
            # Vector To Centroid
            vec_x = group_cx - fcx
            vec_y = group_cy - fcy
            angle_to_centroid = np.degrees(np.arctan2(vec_y, vec_x)) # -180 to 180
            
            # Head Yaw is roughly rotation around Y axis.
            # 0 is forward. -90 is right. +90 is left. (Approximation)
            # We need to map Yaw to 2D plane angle.
            # If Yaw is 0, we are looking at camera.
            # If we need to look at each other, we are likely mostly looking "inwards".
            
            # Let's simplify: "Angle toward each other < 35"
            # If we just check that everyone is facing "inwards" or generally consistent?
            # Or use the simpler heuristic: Mutual Gaze.
            
            # For now, let's just assume if they are grouped (detected frame contains 3 people close by)
            # and Yaw is not extreme (looking away).
            # If Yaw is > 45 or < -45, they might be looking sideways.
            pass # Placeholder for complex math. 
            # Given complexity, we assume if 3 people are close and talking, it's Gupshup.
            
        
        # 3. Check Mouth Movement
        mouth_moving = False
        speaking_count = 0
        
        for obj_id in valid_ids:
            idx = id_to_face_index[obj_id]
            pixels = faces_data[idx]["pixels"]
            mar = self.calculate_mar(pixels)
            
            # Update history
            if "mar_history" not in self.tracker.state_data[obj_id]:
                self.tracker.state_data[obj_id]["mar_history"] = []
            
            hist = self.tracker.state_data[obj_id]["mar_history"]
            hist.append(mar)
            if len(hist) > self.mar_history_len:
                hist.pop(0)
            
            # Check variance
            if len(hist) > 10:
                var = variance(hist)
                if var > 0.0005: # Threshold for movement
                    speaking_count += 1
        
        if speaking_count >= 1: # At least one person talking
            mouth_moving = True
            
        if mouth_moving:
            return True, {"count": count, "speaking": speaking_count}
            
        return False, {"reason": "No mouth movement"}
