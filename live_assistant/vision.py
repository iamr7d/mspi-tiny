import cv2
import numpy as np

# Feature extraction logic for real-time camera assistant
# Must match offline_distillation/extract_features.py exactly

class VisionStack:
    def __init__(self):
        # Initialize resources (cascades)
        try:
            if hasattr(cv2, 'data'):
                self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            else:
                self.face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml') # Try local
        except:
            self.face_cascade = None
            
        self.prev_small_gray = None

    def process_frame(self, frame):
        """
        Input: BGR frame (numpy array)
        Output: Dictionary of features
        """
        # Downsample for speed
        if frame is None:
            return None
        
        # 1. Cheap downsample
        # We need small grayscale for features
        small_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))
        
        # 2. Extract Features
        
        # Brightness
        brightness = np.mean(small_gray) / 255.0
        
        # Edges
        edges = cv2.Canny(small_gray, 100, 200)
        edge_density = np.count_nonzero(edges) / (160 * 120)
        
        # Motion (Requires previous frame)
        motion_mean = 0.0
        motion_std = 0.0
        if self.prev_small_gray is not None:
            diff = cv2.absdiff(small_gray, self.prev_small_gray)
            motion_mean = np.mean(diff) / 255.0
            motion_std = np.std(diff) / 255.0
        
        self.prev_small_gray = small_gray
            
        # Subject detection (Face or Blob)
        face_area = 0.0
        face_dist = 0.0
        face_present = 0
        found_subject = False
        
        # Try face
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(small_gray, 1.1, 4)
            if len(faces) > 0:
                found_subject = True
                face_present = 1
                largest_face = max(faces, key=lambda r: r[2] * r[3])
                fx, fy, fw, fh = largest_face
                
                # Normalize metrics
                face_area = (fw * fh) / (160 * 120)
                cx = fx + fw / 2
                cy = fy + fh / 2
                dx = (cx / 160) - 0.5
                dy = (cy / 120) - 0.5
                face_dist = np.sqrt(dx*dx + dy*dy)
        
        # Fallback blob
        if not found_subject:
            threshold = np.percentile(small_gray, 90) # Top 10%
            ret, thresh = cv2.threshold(small_gray, threshold, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_c = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_c) > 10:
                    x, y, bw, bh = cv2.boundingRect(largest_c)
                    face_area = (bw * bh) / (160 * 120)
                    cx = x + bw / 2
                    cy = y + bh / 2
                    dx = (cx / 160) - 0.5
                    dy = (cy / 120) - 0.5
                    face_dist = np.sqrt(dx*dx + dy*dy)
                    
        # Spatial Competition (Background vs Center)
        center_crop = small_gray[40:80, 60:100]
        bg_contrast = (np.mean(small_gray) - np.mean(center_crop)) / 255.0
        
        # --- A2. Spatial Probability Maps (Normalized [0,1]) ---
        h, w = small_gray.shape
        
        # 1. Edge Map
        s_edges = edges.astype(np.float32) / 255.0
        
        # 2. Motion Map
        if self.prev_small_gray is not None:
             diff_f = cv2.absdiff(small_gray, self.prev_small_gray).astype(np.float32) / 255.0
             s_motion = cv2.GaussianBlur(diff_f, (5, 5), 0) # Smooth noise
        else:
             s_motion = np.zeros((h, w), dtype=np.float32)
             
        # 3. Face/Subject Map
        s_face = np.zeros((h, w), dtype=np.float32)
        if found_subject:
             # Draw gaussian at face location
             # cx, cy, fw, fh from above
             # Normalized coords were calculated, need pixel coords again?
             # Yes: cx, cy are pixel coords in 160x120 space
             # Create a simple gaussian blob
             sigma_x = fw / 2.0
             sigma_y = fh / 2.0
             
             # Grid
             y_grid, x_grid = np.ogrid[:h, :w]
             # (x - cx)^2 / 2sig^2
             gauss = np.exp(-((x_grid - cx)**2 / (2 * sigma_x**2) + (y_grid - cy)**2 / (2 * sigma_y**2)))
             s_face = gauss
             
        # 4. Center Prior
        # Static gaussian at center
        if not hasattr(self, 's_center'):
             cx_c, cy_c = w/2, h/2
             sigma = min(w, h) / 3.0
             y_grid, x_grid = np.ogrid[:h, :w]
             self.s_center = np.exp(-((x_grid - cx_c)**2 / (2 * sigma**2) + (y_grid - cy_c)**2 / (2 * sigma**2)))
             
        return {
            # Features (for inference)
            "features": {
                "brightness": brightness,
                "bg_contrast": bg_contrast,
                "edge_density": edge_density,
                "face_area": face_area,
                "face_dist": face_dist,
                "face_present": face_present,
                "motion_mean": motion_mean,
                "motion_std": motion_std
            },
            # Maps (for spatial proxy v0.2)
            "maps": {
                "s_face": s_face,
                "s_motion": s_motion,
                "s_edges": s_edges,
                "s_center": self.s_center
            }
        }
