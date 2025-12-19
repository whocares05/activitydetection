import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

def create_dummy_data(n_samples=1000):
    """
    Creates synthetic data to demonstrate the training process.
    Features: [head_pitch, head_yaw, head_roll, hand_motion_intensity, has_phone, is_talking, posture_code]
    Labels: 0 (IDLE), 1 (WORKING)
    """
    np.random.seed(42)
    
    # Generate random features
    head_pitch = np.random.normal(0, 30, n_samples)
    head_yaw = np.random.normal(0, 45, n_samples)
    head_roll = np.random.normal(0, 10, n_samples)
    hand_motion = np.random.exponential(0.1, n_samples)
    has_phone = np.random.binomial(1, 0.2, n_samples) # 20% phone usage
    is_talking = np.random.binomial(1, 0.1, n_samples)
    
    # Posture: 0=Unknown, 1=Reclined, 2=Upright, 3=Leaning Forward
    posture = np.random.choice([1, 2, 3], n_samples)
    
    # Logic to assign labels (mimicking our rules to create a dataset)
    labels = []
    
    for i in range(n_samples):
        status = 0 # IDLE
        
        # Working conditions (logic approximation)
        looking_at_screen = abs(head_pitch[i]) < 20 and abs(head_yaw[i]) < 20
        high_motion = hand_motion[i] > 0.05
        leaning_forward = posture[i] == 3
        
        if has_phone[i]:
            status = 0
        elif is_talking[i]:
            status = 0
        elif looking_at_screen:
            if high_motion:
                status = 1
            elif leaning_forward:
                status = 1
            else:
                # Weak working
                status = 1 if np.random.random() > 0.3 else 0
        
        labels.append(status)
        
    df = pd.DataFrame({
        'head_pitch': head_pitch,
        'head_yaw': head_yaw,
        'head_roll': head_roll,
        'hand_motion': hand_motion,
        'has_phone': has_phone,
        'is_talking': is_talking,
        'posture_code': posture,
        'label': labels
    })
    
    return df

def train_model():
    print("Generating dummy training data...")
    df = create_dummy_data()
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    print("Features:", list(X.columns))
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training RandomForest Classifier...")
    # Using RandomForest as requested
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['IDLE', 'WORKING']))
    
    model_filename = 'idle_working_classifier.pkl'
    joblib.dump(clf, model_filename)
    print(f"Model saved to {model_filename}")
    
    print("\nTo use this model:")
    print("1. Collect real data using logic.py (log features to CSV).")
    print("2. Replace create_dummy_data() with pd.read_csv('points.csv').")
    print("3. Re-run this script.")
    print("4. Set use_ml_model=True in IdleDetector.")

if __name__ == "__main__":
    train_model()
