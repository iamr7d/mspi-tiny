class GuidanceSystem:
    def __init__(self):
        self.last_state = None
        self.suggestions = []
        
    def generate_suggestions(self, metrics, features):
        """
        Input: 
            metrics: {dominance, dispersion, conflict}
            features: {face_dist, motion_mean, bg_contrast, ...}
        Output: List of string suggestions
        """
        suggestions = []
        
        dom = metrics['dominance']
        disp = metrics['dispersion']
        conflict = metrics['conflict']
        
        # 1. Dominance Rules
        if dom < 0.3:
            suggestions.append("Subject dominance weak")
        
        # 2. Dispersion Rules
        if disp > 0.7:
             suggestions.append("Attention scattering (high dispersion)")
             
        # 3. Conflict Rules
        if conflict > 0.6:
            suggestions.append("Background competing with subject")
            
        # 4. Framing / Position Rules
        # face_dist is distance from center (0 to ~0.7)
        if features['face_present'] and features['face_dist'] > 0.4:
            suggestions.append("Subject too far from center")
            
        # 5. Contrast Rules
        if features['bg_contrast'] > 0.1: # Background brighter than center
            suggestions.append("Background is brighter than subject")
            
        # 6. Motion Rules
        if features['motion_std'] > 0.1: # High local motion variance?
            suggestions.append("Shake or high motion detected")
            
        # Deduplicate and limit
        return suggestions[:3]
