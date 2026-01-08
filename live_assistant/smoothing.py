from collections import deque
import numpy as np

class TemporalSmoother:
    def __init__(self, window_size=15):
        self.window_size = window_size
        self.buffers = {
            'dominance': deque(maxlen=window_size),
            'dispersion': deque(maxlen=window_size),
            'conflict': deque(maxlen=window_size)
        }
        
    def update(self, metrics):
        """
        Input: dict of current metrics
        Output: dict of smoothed metrics
        """
        smoothed = {}
        for key in self.buffers:
            if key in metrics:
                self.buffers[key].append(metrics[key])
                smoothed[key] = np.mean(self.buffers[key])
            else:
                smoothed[key] = 0.0
        return smoothed
