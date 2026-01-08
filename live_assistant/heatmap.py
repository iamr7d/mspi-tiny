import numpy as np
import cv2

class SpatialProxy:
    def __init__(self):
        pass
        
    def generate_heatmap(self, maps, metrics):
        """
        Implements Equation A4:
        H_proxy = α(dom)·S_face + β(conf)·S_edges + γ(disp)·S_motion + δ·S_center
        """
        dom = metrics['dominance']
        disp = metrics['dispersion']
        conflict = metrics['conflict']
        
        # Coefficients
        alpha = np.clip(0.2 + 0.8 * dom, 0.0, 1.0) # Amplifies face
        beta = np.clip(conflict, 0.0, 1.0)           # Amplifies edges/clutter
        gamma = np.clip(disp, 0.0, 1.0)              # Amplifies motion
        delta = 0.15                                 # Passive center bias
        
        # Weighted Sum
        h_proxy = (alpha * maps['s_face'] +
                   beta * maps['s_edges'] +
                   gamma * maps['s_motion'] +
                   delta * maps['s_center'])
                   
        # Normalize to probability distribution for visualization
        # Avoid div by zero
        total = np.sum(h_proxy)
        if total > 1e-5:
            h_proxy = h_proxy / total
            
        # Rescale to 0-255 for visualization
        # A probability map is usually very localized, so max might be small or large.
        # For viz, we want to normalize min-max to 0-255
        h_viz = cv2.normalize(h_proxy, None, 0, 255, cv2.NORM_MINMAX)
        h_viz = h_viz.astype(np.uint8)
        
        # Apply colormap
        heatmap_color = cv2.applyColorMap(h_viz, cv2.COLORMAP_JET)
        
        return heatmap_color
