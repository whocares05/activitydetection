from utils.geometry_utils import calculate_overlap_or_distance, get_head_pose

class MobileUsageDetector:
    def __init__(self):
        self.phone_class_ids = [67] # COCO class 67 is cell phone
        self.person_class_ids = [0] # COCO class 0 is person
    
    def detect(self, yolo_results, hand_landmarks_list, face_landmarks_list, image_shape):
        """
        Detects mobile usage for multiple people.
        Returns: 
            is_detected (bool): True if at least one person is using mobile
            details (list): List of dicts [{"box": [x1,y1,x2,y2], "conf": float}, ...] for ACTIVE people.
        """
        h, w = image_shape[:2]
        
        phones = []
        persons = []
        
        # 1. Extract Objects
        for box in yolo_results.boxes:
            cls_id = int(box.cls[0])
            coords = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            
            if cls_id in self.phone_class_ids:
                phones.append({"box": coords, "conf": conf})
            elif cls_id in self.person_class_ids:
                persons.append({"box": coords, "conf": conf})
        
        # 2. Extract Hand Boxes
        hands_boxes = []
        if hand_landmarks_list:
            for hand_lm in hand_landmarks_list:
                x_min, y_min = w, h
                x_max, y_max = 0, 0
                for lm in hand_lm.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    x_min = min(x_min, cx)
                    y_min = min(y_min, cy)
                    x_max = max(x_max, cx)
                    y_max = max(y_max, cy)
                hands_boxes.append([x_min, y_min, x_max, y_max])

        active_people = []
        
        # 3. Associate Phone -> Person
        for person in persons:
            p_box = person["box"]
            is_using = False
            
            for phone in phones:
                ph_box = phone["box"]
                
                # Check Overlap: Phone inside Person Box?
                # Distance check handling?
                # Using geometry_utils overlapping.
                # RELAXED THRESHOLD: 100px or relative to box size.
                # For distant people, 100px is huge. We should probably use relative.
                # But typically calculate_overlap_or_distance uses absolute pixels.
                # Let's try a generous fixed buffer for now, or use max(100, p_width/2)
                
                if calculate_overlap_or_distance(p_box, ph_box, threshold_px=100):
                    # Potential Match
                    
                    # Refinement: Is phone in HAND? (High Confidence)
                    # If hands are detected, check overlap with hand
                    detected_in_hand = False
                    if hands_boxes:
                        for hb in hands_boxes:
                            if calculate_overlap_or_distance(ph_box, hb, threshold_px=20):
                                detected_in_hand = True
                                break
                    else:
                        # Fallback for "Sitting Away": 
                        # If no hands detected (likely far), but Phone is overlapping Person, assume usage.
                        # To be safe, ensure phone is "contained" or in upper body area?
                        # For now, strict overlapping is a good enough proxy.
                        detected_in_hand = True # Assume true if overlap + no hand tracking available
                        
                    if detected_in_hand:
                        is_using = True
                        break
            
            if is_using:
                active_people.append(person)
                
        # Return format (bool, list_of_active_people)
        return len(active_people) > 0, active_people
