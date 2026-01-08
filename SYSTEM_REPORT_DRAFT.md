# Tiny-MSPI: Distilling Perceptual Attention Models into Real-Time Cinematography Guidance

**Authors:** [Your Name/Lab]  
**Date:** January 8, 2026

## 1. Abstract
We present **Tiny-MSPI**, a lightweight camera assistant that distills the knowledge of a large-scale multimodal saliency model (MSPI) into an efficient, real-time edge application. Unlike gaze trackers that output coordinates, our system estimates **perceptual risk states**—Dominance, Dispersion, and Conflict—to provide interpretable instrumented guidance for cinematographers. The system runs on CPU (<15ms per frame) and achieves interpretable correlation with ground-truth attention metrics across diverse video domains.

## 2. Motivation
Cinematographers make split-second framing decisions that shape viewer attention. While high-capacity models like MSPI can predict these attention patterns offline, they are too heavy for on-set interactions. We propose a **Teacher-Student** approach:
1.  **Teacher (MSPI):** Analyzes video offline to produce "perceptual ground truth" (Entropy, Max Saliency).
2.  **Student (Tiny-MSPI):** Learns to approximate these states using computationally cheap visual features (Brightness, Motion, Edge Density).

## 3. System Architecture

### 3.1. The Teacher (Offline)
The MSPI model processes video $V$ to generate a probability distribution map $S_t(x,y)$ for each frame $t$. From this, we derive:
- **Maximum Saliency ($M_t$):** Proxy for *Dominance*.
- **Entropy ($H_t$):** Proxy for *Dispersion*.
- **Focus coordinates ($x^*, y^*$):** Center of attention mass.

### 3.2. Feature Extraction (The Student's Eye)
We extract a lightweight feature vector $f_t$ per frame (160x120 resolution):
- **Global:** Brightness, Edge Density (Canny), Motion Energy.
- **Local:** Face/Subject Area, Distance from Center.
- **Relational:** Background-to-Center Contrast.

### 3.3. The Proxy Models
We map $f_t \to \{M_t, H_t\}$ using constrained Decision Trees (depth=5).
- **Dominance Model:** $R^2 \approx 0.56$ (General), $0.96$ (Style-Specific).
- **Dispersion Model:** $R^2 \approx 0.66$ (General), $0.79$ (Style-Specific).

### 3.4. Guidance Inference
The inference engine translates predicted metrics into qualitative suggestions:
- **High Dispersion:** "Attention scattering"
- **Low Dominance:** "Subject dominance weak"
- **High Conflict (Rule-based):** "Background competing with subject"

## 4. Evaluation (Stage A Result)
We scaled training to **12,000 frames** across 6 diverse video sources.

| Metric | Single Video $R^2$ | Multi-Source $R^2$ | Interpretation |
| :--- | :--- | :--- | :--- |
| **Dominance** | 0.96 | 0.56 | Style-dependent structure |
| **Dispersion** | 0.79 | 0.66 | Robust clutter vs. attention link |

**Key Insight:** While global features generalize moderately (R²~0.6), style-specific visual language strongly influences attention. Future work (Stage B) will incorporate *Regime Tagging* (Action vs. Dialogue) to recover high fidelity.

## 5. Deployment
The system runs as a standalone Python application:
- **Latency:** ~12-15ms (Logic + Vision) on standard CPU.
- **Overlay:** Non-intrusive dashboard bars and text.
- **Privacy:** No images preserved; metrics computed on-the-fly.

## 6. Conclusion
Tiny-MSPI demonstrates that high-level perceptual attention traits can be effectively distilled into real-time tools. By avoiding the "AI Gaze Tracker" trap and focusing on **decision support**, we create a valid instrument for the creative industry.

## Next Steps
1.  **Regime Awareness:** Train specialized proxies for Dialogue vs. Action.
2.  **User Study:** Validate suggestions with professional DOPs.
