import numpy as np
import cv2
import math

def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two points."""
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def calculate_ear(eye_landmarks):
    """
    Calculates Eye Aspect Ratio (EAR).
    eye_landmarks: List of (x, y) tuples. 
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    """
    # Vertical distances
    A = calculate_distance(eye_landmarks[1], eye_landmarks[5])
    B = calculate_distance(eye_landmarks[2], eye_landmarks[4])
    # Horizontal distance
    C = calculate_distance(eye_landmarks[0], eye_landmarks[3])
    
    if C == 0:
        return 0.0
    
    ear = (A + B) / (2.0 * C)
    return ear

def get_head_pose(shape, img_w, img_h):
    """
    Estimates head pose (pitch, yaw, roll) from face landmarks.
    shape: List of (x, y) tuples for face landmarks.
    Returns: pitch, yaw, roll angles in degrees.
    """
    # 2D image points. If using MediaPipe 468 landmarks, we use specific generic ones.
    # Nose tip, Chin, Left eye corner, Right eye corner, Left mouth corner, Right mouth corner
    image_points = np.array([
        shape[1],     # Nose tip
        shape[152],   # Chin
        shape[33],    # Left eye left corner
        shape[263],   # Right eye right corner
        shape[61],    # Left mouth corner
        shape[291]    # Right mouth corner
    ], dtype="double")

    # 3D model points (generic face model)
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])

    # Camera internals
    focal_length = img_w
    center = (img_w / 2, img_h / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0, 0, 0

    # Project a 3D point (0, 0, 1000.0) direction to see where it lands
    # (Not strictly necessary for angles, but standard PnP flow)
    
    # Calculate Euler angles
    rmat, jac = cv2.Rodrigues(rotation_vector)
    angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

    # angles: pitch, yaw, roll
    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]
    
    return pitch, yaw, roll

def is_facing(p1_coords, p1_yaw, p2_coords):
    """
    Checks if Person 1 is facing towards Person 2.
    p1_coords: (x, y) center of Person 1
    p1_yaw: Yaw angle of Person 1 in degrees (0 is facing camera, negative/positive depends on system)
    p2_coords: (x, y) center of Person 2
    margin: Angle margin in degrees
    """
    # Calculate angle of line connecting p1 to p2 relative to camera axis
    dx = p2_coords[0] - p1_coords[0]
    dy = p2_coords[1] - p1_coords[1] # Y increases downwards
    
    # Angle of vector p1->p2
    # In image coords: 
    # 0 degrees is right (positive x)
    # 90 degrees is down (positive y)
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    
    # Convert PnP Yaw (usually 0 is forward/camera-z, so we need to map it to image plane angle if possible, 
    # but strictly PnP Yaw describes turning left/right relative to camera).
    # If the user is facing 'right' in the image, PnP yaw might be +ve or -ve depending on convention.
    # Actually, a simpler approximation for "facing each other" in 2D using 3D yaw is:
    # If P1 is on left and P2 is on right: P1 should look right (yaw > check), P2 should look left (yaw < check).
    
    # Let's fallback to specific logic based on relative positions
    # If P2 is to the RIGHT of P1 (dx > 0): P1 should have Yaw indicating looking RIGHT.
    # If P2 is to the LEFT of P1 (dx < 0): P1 should have Yaw indicating looking LEFT.
    
    # Assuming MediaPipe/OpenCV PnP standard:
    # Yaw positive = Turn head to right (viewer's left? No, usually model's left). 
    # Let's assume standard right-hand rule or test. 
    # Typically: +Yaw is looking to the left of the image (Head turns left), -Yaw is looking right.
    # Let's calibrate visually later or assume:
    # +Yaw -> Person LOOKS LEFT (Image Left)
    # -Yaw -> Person LOOKS RIGHT (Image Right)
    
    # Logic:
    # Vector P1->P2. 
    # If P2 is on Right of P1 (P1.x < P2.x): P1 needs -Yaw (looking right)
    # If P2 is on Left of P1 (P1.x > P2.x): P1 needs +Yaw (looking left)
    
    threshold = 10 # degrees, meaningful turn
    
    if p2_coords[0] > p1_coords[0]: # P2 is to the right
        return p1_yaw < -threshold # P1 looks right
    else: # P2 is to the left
        return p1_yaw > threshold # P1 looks left

def calculate_overlap_or_distance(box1, box2, threshold_px=20):
    """
    Checks if box1 overlaps with box2 OR is within threshold_px.
    box: [x1, y1, x2, y2]
    """
    # Overlap check
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    overlap_x = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
    overlap_y = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
    
    if overlap_x > 0 and overlap_y > 0:
        return True
    
    # Distance check (Manhattan or Euclidean between closest edges)
    # Approximation: centers distance? No, accurate distance between rectangles.
    
    left = x2_max < x1_min
    right = x1_max < x2_min
    bottom = y2_max < y1_min
    top = y1_max < x2_min # y1_max < y2_min actually
    
    # Determine the closest points constraints
    # Simply check if centers are close enough relative to sizes?
    # Or strict pixel distance.
    
    # Let's use nearest distance
    dist_x = 0
    if x2_max < x1_min: dist_x = x1_min - x2_max
    elif x1_max < x2_min: dist_x = x2_min - x1_max
    
    dist_y = 0
    if y2_max < y1_min: dist_y = y1_min - y2_max
    elif y1_max < y2_min: dist_y = y2_min - y1_max
    
    dist = math.sqrt(dist_x**2 + dist_y**2)
    return dist < threshold_px
