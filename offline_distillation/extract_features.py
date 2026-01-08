import cv2
import pandas as pd
import numpy as np
import os
import glob

# Paths
# Adjust paths relative to this script location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # mspi-tiny
WORKSPACE_DIR = os.path.dirname(BASE_DIR)

VIDEO_DIR_1 = os.path.join(WORKSPACE_DIR, "video_out")
VIDEO_DIR_2 = os.path.join(WORKSPACE_DIR, "Videos")
STATS_DIR = os.path.join(WORKSPACE_DIR, "output_stats")
OUTPUT_FILE = os.path.join(BASE_DIR, "data", "training_features.csv")

# Feature extractors
# Fallback to simple blob detection if cascade not found
try:
    if hasattr(cv2, 'data'):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    else:
        # Try common paths or fail gracefully
        face_cascade = None
except:
    face_cascade = None

def get_cheap_features(frame, prev_frame=None):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Brightness
    brightness = np.mean(gray) / 255.0
    
    # Edges
    # Downsample for speed?
    small = cv2.resize(gray, (160, 120))
    edges = cv2.Canny(small, 100, 200)
    edge_density = np.count_nonzero(edges) / (160 * 120)
    
    # Subjects (Face or Bright Blob)
    face_area = 0.0
    face_dist = 0.0
    face_present = 0 # Confidence flag
    
    found_subject = False
    
    # Try face detection first
    if face_cascade is not None:
        faces = face_cascade.detectMultiScale(small, 1.1, 4)
        if len(faces) > 0:
            found_subject = True
            face_present = 1
            largest_face = max(faces, key=lambda r: r[2] * r[3])
            fx, fy, fw, fh = largest_face
            face_area = (fw * fh) / (160 * 120)
            cx = fx + fw / 2
            cy = fy + fh / 2
            dx = (cx / 160) - 0.5
            dy = (cy / 120) - 0.5
            face_dist = np.sqrt(dx*dx + dy*dy)
            
    # Fallback: Brightest Spot / Blob
    if not found_subject:
        # Simple threshold for "interesting" regions
        # Top 10% brightness
        threshold = np.percentile(small, 90)
        ret, thresh = cv2.threshold(small, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_c = max(contours, key=cv2.contourArea)
            blob_area = cv2.contourArea(largest_c)
            if blob_area > 10: # Min size
                x, y, bw, bh = cv2.boundingRect(largest_c)
                face_area = (bw * bh) / (160 * 120) # Treat as subject area
                
                cx = x + bw / 2
                cy = y + bh / 2
                dx = (cx / 160) - 0.5
                dy = (cy / 120) - 0.5
                face_dist = np.sqrt(dx*dx + dy*dy)
    
    # Motion - Improved
    motion_mean = 0.0
    motion_std = 0.0
    if prev_frame is not None:
        diff = cv2.absdiff(small, prev_frame)
        motion_mean = np.mean(diff) / 255.0
        motion_std = np.std(diff) / 255.0
        
    # Spatial Competition (Background vs Center)
    # small is 160x120. Center region y:40-80, x:60-100
    center_crop = small[40:80, 60:100]
    # Positive if background is brighter than center (distraction)
    # Negative if center is brighter (focus)
    # Using simple mean difference as proxy for contrast/conflict
    bg_contrast = (np.mean(small) - np.mean(center_crop)) / 255.0

    return {
        "brightness": brightness,
        "bg_contrast": bg_contrast,
        "edge_density": edge_density,
        "face_area": face_area,
        "face_dist": face_dist,
        "face_present": face_present,
        "motion_mean": motion_mean,
        "motion_std": motion_std
    }, small

def find_video_path(basename):
    # Try multiple extensions and dirs
    for d in [VIDEO_DIR_1, VIDEO_DIR_2]:
        for ext in ['.mp4', '.avi', '.mov', '.mkv']:
            p = os.path.join(d, f"{basename}{ext}")
            if os.path.exists(p):
                return p
    return None

def process_video(vid_name):
    # Resolve video path
    vid_path = find_video_path(vid_name)
    stats_path = os.path.join(STATS_DIR, f"{vid_name}_perframe.csv")
    
    if not vid_path or not os.path.exists(stats_path):
        # Silent skip if video not found
        if not vid_path:
             print(f"Skipping {vid_name}: Video not found in {VIDEO_DIR_1} or {VIDEO_DIR_2}")
        return []

    print(f"Processing {vid_name} from {vid_path}...")
    
    # Load stats
    df = pd.read_csv(stats_path)
    # Ensure sorted by frame
    try:
        df = df.sort_values("frame")
    except KeyError:
        print(f"Skipping {vid_name}, 'frame' column not found.")
        return []
    
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Failed to open video: {vid_path}")
        return []

    data = []
    prev_gray = None
    prev_entropy = None
    
    # Map frame indices to rows
    stats_map = {row['frame']: row for _, row in df.iterrows()}
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Check for match (try 0-based or 1-based)
        # CSVs in output_stats seem to be 1-based or timestamps? 
        # "badguyclub_perframe.csv" had 15, 16...
        # We will check both
        
        row = stats_map.get(frame_idx)
        if row is None:
            # Some CSVs are 1-based
            row = stats_map.get(frame_idx + 1)
            
        if row is not None:
            # Found a match
            feats, gray = get_cheap_features(frame, prev_gray)
            prev_gray = gray
            
            # Combine
            entry = feats.copy()
            entry['mspi_entropy'] = row['entropy']
            entry['mspi_max'] = row['max']
            entry['mspi_focus_x'] = row['focus_x']
            entry['mspi_focus_y'] = row['focus_y']
            
            # Temporal Context
            if prev_entropy is not None:
                entry['mspi_delta_entropy'] = row['entropy'] - prev_entropy
            else:
                entry['mspi_delta_entropy'] = 0.0
            prev_entropy = row['entropy']
            
            data.append(entry)
            
            if frame_idx % 100 == 0:
                print(f"Processed frame {frame_idx}", end='\r')
            
            if len(data) >= 2000: # Sampling limit for speed
                break
        else:
             # Just update motion ref
             prev_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))

        frame_idx += 1
        
    cap.release()
    print(f"\n{vid_name}: Extracted {len(data)} frames.")
    return data

def main():
    all_data = []
    # Auto-discover videos that have stats
    perframe_files = glob.glob(os.path.join(STATS_DIR, "*_perframe.csv"))
    
    print(f"Found {len(perframe_files)} stat files. Matching with videos...")
    
    count = 0
    for p in perframe_files:
        if count >= 6: break # Limit to 6 for speed in demo
        basename = os.path.basename(p).replace("_perframe.csv", "")
        # Process
        res = process_video(basename)
        if res:
            all_data.extend(res)
            count += 1
        
    if not all_data:
        print("No data extracted.")
        return

    df_out = pd.DataFrame(all_data)
    df_out.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(df_out)} training samples to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
