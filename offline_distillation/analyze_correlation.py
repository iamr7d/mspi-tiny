import pandas as pd
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_features.csv")

def main():
    df = pd.read_csv(DATA_PATH)
    
    # Cheap features
    features = ['brightness', 'bg_contrast', 'edge_density', 'face_area', 'face_dist', 'face_present', 'motion_mean', 'motion_std']
    
    # Targets
    targets = ['mspi_entropy', 'mspi_max', 'mspi_focus_x', 'mspi_focus_y', 'mspi_delta_entropy']
    
    # Compute correlation
    corr_matrix = df[features + targets].corr()
    
    # Extract only the relevant part (features vs targets)
    relevant_corr = corr_matrix.loc[features, targets]
    
    print("Feature List:")
    print(features)
    print("\nCorrelation Table (Features vs Targets):")
    print(relevant_corr)
    
    # Also save it for reference
    relevant_corr.to_csv(os.path.join(BASE_DIR, "data", "correlation_analysis.csv"))

if __name__ == "__main__":
    main()
