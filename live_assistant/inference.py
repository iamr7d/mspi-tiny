import pickle
import yaml
import os
import pandas as pd
import numpy as np

class InferenceEngine:
    def __init__(self, assets_dir):
        self.assets_dir = assets_dir
        self.model_dominance = None
        self.model_dispersion = None
        self.rules = None
        
        self.load_assets()
        
    def load_assets(self):
        # Load models
        with open(os.path.join(self.assets_dir, "model_dominance.pkl"), "rb") as f:
            self.model_dominance = pickle.load(f)
            
        with open(os.path.join(self.assets_dir, "model_dispersion.pkl"), "rb") as f:
            self.model_dispersion = pickle.load(f)
            
        # Load rules/config
        with open(os.path.join(self.assets_dir, "perceptual_rules.yaml"), "r") as f:
            self.rules = yaml.safe_load(f)
            
    def predict(self, features):
        """
        Input: Dict of features (from VisionStack)
        Output: Dict of perceptual metrics (0-1)
        """
        # Prepare DataFrame for sklearn (single row)
        # Columns must match training: ['brightness', 'edge_density', 'face_area', 'face_dist', 'motion']
        # Wait, our new models from extract_features.py might have different inputs?
        # Let's check extract_features.py vs train_proxies.py
        
        # train_proxies.py used:
        # X = df[['brightness', 'edge_density', 'face_area', 'face_dist', 'motion']]
        # BUT we just updated extract_features.py to produce motion_mean, motion_std, bg_contrast...
        # We need to make sure the MODELS were trained on the NEW features.
        # CRITIQUE: We trained models BEFORE updating the feature extraction script fully? 
        # Or did we re-run training?
        
        # The user history shows:
        # 1. Ran extract_features.py (failed)
        # 2. Fixed extract_features.py
        # 3. Ran extract_features.py (success) -> Saved 26k samples
        # 4. Ran train_proxies.py -> Used ['brightness', 'edge_density', 'face_area', 'face_dist', 'motion']
        # 5. THEN we updated extract_features.py to add motion_mean, motion_std, bg_contrast (Refined)
        # 6. Ran extraction again (Refined).
        # 7. BUT WE DID NOT RE-RUN TRAIN_PROXIES with the new features!
        
        # We must re-run training with the new feature set before inference will work correctly with the new features.
        # However, for now, to avoid blocking, I will assume we will re-train or I should map the new features to old inputs if possible?
        # No, the "Refined" extraction saved to the SAME output file (training_features.csv).
        # So we just need to re-run train_proxies.py to update the models to use the new columns.
        
        # Check current implementation of inference assuming models ARE updated.
        # I will update train_proxies.py in the next step to be sure.
        
        input_cols = ['brightness', 'bg_contrast', 'edge_density', 'face_area', 'face_dist', 'face_present', 'motion_mean', 'motion_std']
        
        df = pd.DataFrame([features])
        # Ensure column order
        X = df[input_cols]
        
        dom_pred = self.model_dominance.predict(X)[0]
        dis_pred = self.model_dispersion.predict(X)[0]
        
        # Compute Conflict (Rule based as per YAML)
        # rule: '0.5 * motion + 0.5 * edge_density' (Old rule)
        # New Conflict idea: High motion + High visual clutter + High Background Contrast
        # conflict = (motion_mean * 0.4) + (edge_density * 0.3) + (max(0, bg_contrast) * 0.3)
        
        conflict = (features['motion_mean'] * 0.4) + (features['edge_density'] * 0.3) + (max(0, features['bg_contrast']) * 0.3)
        conflict = min(1.0, conflict)
        
        return {
            "dominance": float(dom_pred),
            "dispersion": float(dis_pred),
            "conflict": float(conflict)
        }
