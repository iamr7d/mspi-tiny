import cv2
import numpy as np
import os
import sys
import time

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# Import modules
from vision import VisionStack
from inference import InferenceEngine
from guidance import GuidanceSystem
from smoothing import TemporalSmoother

def draw_bars(img, metrics):
    """
    Draws dashboard bars on the image
    """
    h, w = img.shape[:2]
    
    # Config
    bar_w = 200
    bar_h = 20
    x_start = 20
    y_start = h - 150
    spacing = 30
    
    # Colors (BGR)
    c_dom = (0, 255, 0)   # Green
    c_disp = (0, 200, 255) # Orange/Yellow
    c_conf = (0, 0, 255)  # Red
    c_bg = (50, 50, 50)
    
    # 1. Dominance
    cv2.putText(img, "Dominance", (x_start, y_start - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.rectangle(img, (x_start, y_start), (x_start + bar_w, y_start + bar_h), c_bg, -1)
    val_w = int(metrics['dominance'] * bar_w)
    cv2.rectangle(img, (x_start, y_start), (x_start + val_w, y_start + bar_h), c_dom, -1)
    cv2.putText(img, f"{metrics['dominance']:.2f}", (x_start + bar_w + 10, y_start + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c_dom, 1)
    
    # 2. Dispersion
    y_next = y_start + spacing
    cv2.putText(img, "Dispersion", (x_start, y_next - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.rectangle(img, (x_start, y_next), (x_start + bar_w, y_next + bar_h), c_bg, -1)
    val_w = int(metrics['dispersion'] * bar_w)
    cv2.rectangle(img, (x_start, y_next), (x_start + val_w, y_next + bar_h), c_disp, -1)
    cv2.putText(img, f"{metrics['dispersion']:.2f}", (x_start + bar_w + 10, y_next + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c_disp, 1)

    # 3. Conflict
    y_next = y_next + spacing
    cv2.putText(img, "Conflict", (x_start, y_next - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.rectangle(img, (x_start, y_next), (x_start + bar_w, y_next + bar_h), c_bg, -1)
    val_w = int(metrics['conflict'] * bar_w)
    cv2.rectangle(img, (x_start, y_next), (x_start + val_w, y_next + bar_h), c_conf, -1)
    cv2.putText(img, f"{metrics['conflict']:.2f}", (x_start + bar_w + 10, y_next + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c_conf, 1)

def draw_overlay(img, features, suggestions):
    h, w = img.shape[:2]
    
    # 1. Face/Subject Box (if present)
    # We need to re-scale normalized coords to screen
    # VisionStack returns normalized face_area, face_dist etc, but not the rect itself in the return dict (optimization)
    # Ideally we'd pass the rect back out, but for now let's just show general center guides
    
    # Center Crosshair
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 10, cy), (cx + 10, cy), (100, 100, 100), 1)
    cv2.line(img, (cx, cy - 10), (cx, cy + 10), (100, 100, 100), 1)
    
    # 2. Suggestions Text
    # Top-center, large font
    y_text = 50
    for s in suggestions:
        # Text background
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (w//2 - tw//2 - 10, y_text - th - 10), (w//2 + tw//2 + 10, y_text + 10), (0, 0, 0), -1)
        cv2.putText(img, s, (w//2 - tw//2, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y_text += 40

def main():
    print("Initializing MSPI-Tiny Live Assistant...")
    
    vision = VisionStack()
    inference = InferenceEngine(ASSETS_DIR)
    guidance = GuidanceSystem()
    smoother = TemporalSmoother(window_size=10) # Smooth over 10 frames
    
    # Try open webcam
    cap = cv2.VideoCapture(0)
    # If no webcam, try a scalable fallback (e.g. video file or noise)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        # Optional: try to open a test video if provided as arg
        if len(sys.argv) > 1:
            cap = cv2.VideoCapture(sys.argv[1])
        else:
            return

    print("Camera started. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        start_t = time.time()
        
        # 1. Vision Features
        features = vision.process_frame(frame)
        if features is None:
            continue
            
        # 2. Perceptual Inference
        raw_metrics = inference.predict(features)
        metrics = smoother.update(raw_metrics)
        
        # 3. Guidance
        suggestions = guidance.generate_suggestions(metrics, features)
        
        # 4. Visualization
        draw_bars(frame, metrics)
        draw_overlay(frame, features, suggestions)
        
        # Latency Stats
        dt = (time.time() - start_t) * 1000
        cv2.putText(frame, f"Latency: {dt:.1f}ms", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imshow('MSPI-Tiny Assistant', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
