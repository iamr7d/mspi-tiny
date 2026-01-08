import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_features.csv")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

def train():
    df = pd.read_csv(DATA_PATH)
    
    # Inputs (Updated Feature Set)
    input_features = ['brightness', 'bg_contrast', 'edge_density', 'face_area', 'face_dist', 'face_present', 'motion_mean', 'motion_std']
    X = df[input_features]
    
    # Needs fillna?
    X = X.fillna(0)
    
    # Targets
    # Dominance: normalized max (approx)
    # The max values are tiny around 2e-05, we should probably standardize or just predict as is then normalize in post
    # Actually, we want a score 0-1.
    # Let's see the range of max
    print("MSPI Max range:", df['mspi_max'].min(), df['mspi_max'].max())
    
    # Target 1: Dominance
    # We will use Quantile Transformer or just simple min-max to 0-1 based on training data
    max_val = df['mspi_max'].quantile(0.99) # robustness
    min_val = df['mspi_max'].min()
    y_dominance = (df['mspi_max'] - min_val) / (max_val - min_val)
    y_dominance = y_dominance.clip(0, 1)

    # Target 2: Dispersion
    # Entropy maps to dispersion
    # Higher entropy = higher dispersion
    print("MSPI Entropy range:", df['mspi_entropy'].min(), df['mspi_entropy'].max())
    # Entropy seems to be around 11-13?
    e_min = df['mspi_entropy'].min()
    e_max = df['mspi_entropy'].quantile(0.99)
    y_dispersion = (df['mspi_entropy'] - e_min) / (e_max - e_min)
    y_dispersion = y_dispersion.clip(0, 1)
    
    # Target 3: Conflict
    # We don't have explicit conflict. We can approximate it by spatial variance maybe?
    # But we didn't extract spatial variance in extract_features.py (only focus_x, focus_y).
    # We'll skip training conflict for now, or approximate it as (motion * edge_density) later in rules.
    # PROMPT: "Attention Conflict ≈ f(brightness_competition, background_faces)" -> We can just implement this as a rule.
    
    # Train Models
    # Using Decision Trees for interpretability and non-linearity
    model_dominance = DecisionTreeRegressor(max_depth=5, min_samples_leaf=50)
    model_dispersion = DecisionTreeRegressor(max_depth=5, min_samples_leaf=50)
    
    X_train, X_test, y_dom_train, y_dom_test = train_test_split(X, y_dominance, test_size=0.2, random_state=42)
    _, _, y_dis_train, y_dis_test = train_test_split(X, y_dispersion, test_size=0.2, random_state=42)
    
    model_dominance.fit(X_train, y_dom_train)
    model_dispersion.fit(X_train, y_dis_train)
    
    print(f"Dominance R2: {model_dominance.score(X_test, y_dom_test):.3f}")
    print(f"Dispersion R2: {model_dispersion.score(X_test, y_dis_test):.3f}")
    
    # Save
    with open(os.path.join(ASSETS_DIR, "model_dominance.pkl"), "wb") as f:
        pickle.dump(model_dominance, f)
        
    with open(os.path.join(ASSETS_DIR, "model_dispersion.pkl"), "wb") as f:
        pickle.dump(model_dispersion, f)
        
    # Save normalizers
    norm_stats = {
        'dominance_min': float(min_val),
        'dominance_scale': float(max_val - min_val),
        'dispersion_min': float(e_min),
        'dispersion_scale': float(e_max - e_min)
    }
    
    # Generate a simple yaml rule file for "Conflict" and metadata
    import yaml
    rules = {
        'inputs': ['brightness', 'edge_density', 'face_area', 'face_dist', 'motion'],
        'models': {
            'dominance': 'model_dominance.pkl',
            'dispersion': 'model_dispersion.pkl'
        },
        'normalization': norm_stats,
        'conflict_rule': '0.5 * motion + 0.5 * edge_density', # Simple heuristic for now
        'thresholds': {
            'dominance_low': 0.3,
            'dispersion_high': 0.7,
            'conflict_high': 0.6
        }
    }
    
    with open(os.path.join(ASSETS_DIR, "perceptual_rules.yaml"), "w") as f:
        yaml.dump(rules, f)
        
    print("Saved models and rules to assets/")

if __name__ == "__main__":
    train()
