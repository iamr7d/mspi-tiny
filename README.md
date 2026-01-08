# Real-Time Perceptual Attention Camera Assistant (MSPI-Tiny)

## Mission Statement
**We distill perceptual attention priors into lightweight camera guidance systems.**

This project builds a real-time camera assistant that estimates **perceptual attention tendencies** (not gaze) to provide decision support for cinematographers. It runs efficiently on edge devices (Raspberry Pi / Jetson) by using **perceptual proxies** trained from the offline MSPI teacher model.

It does **NOT** run the full MSPI model on the device. It runs efficient, interpretable decision trees that approximate the perceptual manifold learned by MSPI.

## System Architecture

Split into three layers:
1. **Offline MSPI Server (Teacher)**: Generates ground truth saliency/attention data from video.
2. **Distillation Layer**: Learns mappings from cheap image features (brightness, motion, edges) to attention metrics (dominance, dispersion).
3. **Live Camera Assistant (Student)**: Runs on edge device, applying distilled rules to live video in <100ms.

## Core Metrics
The assistant estimates three key perceptual states:
- **Dominance**: How strongly the main subject commands attention.
- **Dispersion**: How spread out or scattered the viewer's attention is likely to be.
- **Conflict**: The degree to which background elements or motion compete with the subject.

## Usage

### 1. Requirements
- Python 3.8+
- OpenCV (`pip install opencv-python`)
- Pandas, Numpy, Scikit-Learn (`pip install pandas numpy scikit-learn`)
- PyYAML (`pip install pyyaml`)

### 2. Running Live Assistant
Ensure you have a webcam connected or provide a video path.
```bash
cd live_assistant
python app.py [optional_video_path]
```
The interface will show:
- Real-time video feed.
- **Perceptual Dashboard**: Bars for Dominance, Dispersion, Conflict.
- **Guidance Overlay**: Text suggestions like "Subject dominance weak" or "Background competing".

### 3. Training (Offline)
If you want to retrain the proxies on new data:
1. Place videos in `MSPI/video_out/` and MSPI outputs in `MSPI/output_stats/`.
2. Run feature extraction: `python offline_distillation/extract_features.py`
3. Train models: `python offline_distillation/train_proxies.py`

## What This System Is
- A perceptual risk & guidance system for framing.
- A tool for decision support.
- Interpretable and lightweight.

## What This System Is NOT
- A gaze tracker.
- An autonomous framing system.
- An LLM-based agent.
- A generative AI. 

