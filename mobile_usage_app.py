import cv2
import time
from detection import ObjectDetector
from tracking import PersonTracker
from logic import MobileUsageLogic

def main():
    # Configuration
    VIDEO_SOURCE = 0 # Webcam or path to file
    SHOW_GUI = True
    
    # Initialize components
    print("Initializing Mobile Usage Detection System...")
    detector = ObjectDetector("yolov8n.pt")
    # Separate tracker instance as requested, though logic might duplicate object loading slightly, 
    # it ensures modularity as per design. 
    # Actually, we need to be careful: 
    # tracking.py tracks Persons.
    # detection.py detects everything but we only need Phones from it if tracker handles Persons.
    # Let's use tracker for Persons, and detector for Phones.
    
    tracker = PersonTracker("yolov8n.pt") 
    logic = MobileUsageLogic()
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Cannot open video source {VIDEO_SOURCE}")
        return

    prev_time = time.time()
    
    print("System Ready. Press 'q' to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        current_time = time.time()
        dt = current_time - prev_time
        prev_time = current_time
        fps = 1 / dt if dt > 0 else 0
        
        # 1. Track Persons
        tracked_persons = tracker.track_persons(frame)
        
        # 2. Detect Phones (raw detection)
        # We ignore 'persons' from this call as we have tracked ones
        _, phones = detector.detect(frame)
        
        # 3. Logic & State Update
        states = logic.process(frame, tracked_persons, phones, dt)
        
        # 4. Visualization
        # Draw Persons and Status
        for person in tracked_persons:
            x1, y1, x2, y2, pid, conf = person
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            p_state = states.get(pid)
            
            color = (0, 255, 0) # Green = Safe
            label = f"ID: {pid}"
            sub_label = ""
            
            if p_state:
                if p_state.is_using_mobile:
                    color = (0, 0, 255) # Red = Using Mobile
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4) # Thick border
                    label += " USING PHONE"
                else:
                    # Show timer progress if detecting
                    if p_state.mobile_active_time > 0:
                        color = (0, 165, 255) # Orange = Potential
                        sub_label = f"Wait: {p_state.mobile_active_time:.1f}s"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if sub_label:
                cv2.putText(frame, sub_label, (x1, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw Phones (Debug)
        for phone in phones:
            x1, y1, x2, y2, conf = phone
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(frame, "Phone", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # UI Info
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if SHOW_GUI:
            cv2.imshow("Mobile Usage Detection", frame)
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
