import math
from collections import OrderedDict

class CentroidTracker:
    def __init__(self, max_disappeared=50, max_distance=50):
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.state_data = OrderedDict() # Store generic data per ID (e.g. blink count, talking state)
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.state_data[self.next_object_id] = {} # Initialize empty state
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.state_data[object_id]

    def update(self, rects):
        """
        rects: List of bounding box tuples (startX, startY, endX, endY)
        Returns: self.objects (id -> centroid)
        """
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = []
        for (startX, startY, endX, endY) in rects:
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            input_centroids.append((cX, cY))

        if len(self.objects) == 0:
            for i in range(0, len(input_centroids)):
                self.register(input_centroids[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Calculate distances between input centroids and existing object centroids
            # Simple greedy assignment
            D = []
            for i in range(len(object_centroids)):
                row = []
                for j in range(len(input_centroids)):
                    dist = math.sqrt((object_centroids[i][0]-input_centroids[j][0])**2 + (object_centroids[i][1]-input_centroids[j][1])**2)
                    row.append(dist)
                D.append(row)

            # Find smallest distance
            used_rows = set()
            used_cols = set()
            
            # Sort by distance
            # Flatten D to (row, col, dist)
            matches = []
            for r in range(len(D)):
                for c in range(len(D[r])):
                    matches.append((r, c, D[r][c]))
            matches.sort(key=lambda x: x[2])
            
            for (r, c, dist) in matches:
                if r in used_rows or c in used_cols:
                    continue
                
                if dist > self.max_distance:
                    continue
                
                object_id = object_ids[r]
                self.objects[object_id] = input_centroids[c]
                self.disappeared[object_id] = 0
                used_rows.add(r)
                used_cols.add(c)
                
            unused_rows = set(range(len(D))) - used_rows
            unused_cols = set(range(len(D[0]))) - used_cols
            
            # Handle disappeared
            for r in unused_rows:
                object_id = object_ids[r]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # Handle new objects
            for c in unused_cols:
                self.register(input_centroids[c])

        return self.objects
