from ultralytics import YOLO

class PersonTracker:
    def __init__(self, model_path="yolov8n.pt"):
        """
        Initialize YOLOv8 model specifically for tracking persons.
        Using the built-in ByteTrack from Ultralytics.
        """
        self.model = YOLO(model_path)
        
    def track_persons(self, frame):
        """
        Track persons in the frame.
        Returns:
            tracked_persons (list): List of [x1, y1, x2, y2, id, conf]
        """
        # Classes=0 limits tracking to Persons only
        # tracker="bytetrack.yaml" is default but explicit is good. 
        # Using persist=True for ID persistence across frames.
        results = self.model.track(frame, persist=True, verbose=False, classes=[0], tracker="bytetrack.yaml")[0]
        
        tracked_persons = []
        
        if results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            
            for box, track_id, conf in zip(boxes, ids, confs):
                # Format: [x1, y1, x2, y2, id, conf]
                tracked_persons.append(box.tolist() + [int(track_id), float(conf)])
                
        return tracked_persons
