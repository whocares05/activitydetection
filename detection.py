import cv2
import numpy as np
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt"):
        """
        Initialize YOLOv8 model for person and cell phone detection.
        """
        print(f"Loading YOLO model from {model_path}...")
        self.model = YOLO(model_path)
        # Class IDs for COCO: 0 = Person, 67 = Cell phone
        self.target_classes = [0, 67]

    def detect(self, frame):
        """
        Perform detection on a single frame.
        Returns: 
            persons (list): List of [x1, y1, x2, y2, conf] for persons
            phones (list): List of [x1, y1, x2, y2, conf] for phones
        """
        results = self.model(frame, verbose=False, classes=self.target_classes)[0]
        
        persons = []
        phones = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            coords = box.xyxy[0].cpu().numpy().tolist() # [x1, y1, x2, y2]
            conf = float(box.conf[0])
            
            detection = coords + [conf]
            
            if cls_id == 0:
                persons.append(detection)
            elif cls_id == 67:
                phones.append(detection)
                
        return persons, phones
