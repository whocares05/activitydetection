import time

class ActivityMonitor:
    def __init__(self, thresholds, grace_period=10.0):
        """
        Args:
            thresholds (dict): {activity_name: duration_seconds}
            grace_period (float): Seconds to wait before resetting timer if activity is lost.
        """
        self.thresholds = thresholds
        self.grace_period = grace_period
        
        # State: {person_id: {activity_name: {'start_time': float, 'accumulated': float, 'last_seen': float, 'confirmed': bool}}}
        self.states = {}

    def update(self, person_id, activity_name, is_active, timestamp):
        """
        Updates the state of an activity for a person.
        
        Returns:
            duration (float): Current valid duration of activity.
            is_confirmed (bool): True if duration > threshold.
        """
        if person_id not in self.states:
            self.states[person_id] = {}
            
        p_state = self.states[person_id]
        
        if activity_name not in p_state:
            p_state[activity_name] = {
                'start_time': None,     # Time when we officially started counting (minus interruptions)
                'accumulated': 0.0,     # Time logged before current continuous session
                'last_seen': 0.0,       # Last wall time we saw this activity
                'first_seen_session': 0.0 # Start of current detection session
            }
            
        state = p_state[activity_name]
        
        if is_active:
            # Activity is HAPPENING right now
            if state['last_seen'] == 0.0:
                 # First time ever or after full reset
                 state['last_seen'] = timestamp
                 state['first_seen_session'] = timestamp
                 # accumulated stays 0
            else:
                # Was seen recently
                time_diff = timestamp - state['last_seen']
                
                if time_diff > self.grace_period:
                    # Grace period exceeded! Reset.
                    state['accumulated'] = 0.0
                    state['first_seen_session'] = timestamp
                else:
                    # Within grace period (or continuous), treat as continuous
                    # However, we don't count the gap time towards the activity duration?
                    # User said "computer even count if interupted". 
                    # Usually this means "don't reset". It doesn't necessarily mean "count the empty time".
                    # But if it's "disturbed midway", usually we just bridge the gap.
                    # Let's count the gap if it's small (grace period).
                    pass
            
            state['last_seen'] = timestamp
            
            # Duration = Accumulated + (Current Time - Session Start)
            # Actually simpler logic:
            # We track 'active_since'. If interruption < grace, we don't move 'active_since'.
            # If interruption > grace, we move 'active_since' to now.
            
        else:
            # Activity NOT detecting right now
            # Check if we should reset
            if state['last_seen'] > 0 and (timestamp - state['last_seen'] > self.grace_period):
                 # Period expired
                 state['accumulated'] = 0.0
                 state['last_seen'] = 0.0
                 state['first_seen_session'] = 0.0
                 
        # Calculate current duration for feedback
        current_duration = 0.0
        if state['last_seen'] > 0:
            # We are either active or in grace period
            # Total duration = (last_seen - first_seen_session) + accumulated?
            # Wait, straightforward: 
            # Duration is time elapsed since we started tracking this block.
            current_duration = state['accumulated'] + (state['last_seen'] - state['first_seen_session'])
            
            # If we are strictly in "active" frame, it grows. 
            # If we are in "grace", it stays static at last value until we see it again or it resets.
        
        threshold = self.thresholds.get(activity_name, 60.0)
        is_confirmed = current_duration >= threshold
        
        return current_duration, is_confirmed
