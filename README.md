# TouchDesigner AR Portal & Slingshot System (Python 3.14+ Ready) 🚀

A high-performance Augmented Reality (AR) interactive suite featuring real-time **Inertial Dead-Reckoning Hand Tracking**, **3D Spatial Portals**, **TouchDesigner-Style Generative Motion Trails**, and a **Jarvis Holographic Slingshot ("Lastik") Physics Engine**.

Fully compatible with **Python 3.14.6** and **MediaPipe 1.0.0+ Tasks API**, with legacy fallback support.

---

## ✨ Features & Enhancements

- 🏎️ **Inertial Motion Prediction (`InertialHandPredictor`)**:
  - **No More Tracking Drops**: Resolves hand disappearance during fast movement and motion blur!
  - **Dead Reckoning & EMA Smoothing**: Stores landmark velocity vectors ($\vec{v}_x, \vec{v}_y$) and extrapolates positions for 8–10 frames during high-speed swings, keeping the portal and slingshot **100% solid, lock-on, and flicker-free**.
- 🎨 **TouchDesigner-Style Generative Visual Engine (`TouchDesignerEngine`)**:
  - **Feedback TOP Decay Accumulation**: Recreates TouchDesigner's iconic `Feedback TOP` operator. Blends current frame with decayed historical frames ($I_{\text{out}} = \alpha I_{\text{curr}} + \beta I_{\text{prev\_decay}}$), producing glowing neon motion trails.
  - **Chromatic Channel Displacement**: Dynamically shifts RGB channels based on hand velocity and acceleration.
- ⚡ **High-FPS Asynchronous Pipeline (`ThreadedWebcamStream`)**: Non-blocking background thread camera reader that eliminates camera I/O latency, boosting frame rates up to 60–120+ FPS.
- 🎯 **Jarvis Holographic Slingshot ("Lastik") Physics Engine**: Spawns 3D glowing energy orbs with elastic tension bands, parabolic trajectory prediction, particle explosions, and wall bounce physics.
- 🌀 **3D Quad Perspective AR Portal**: 3D spatial warping (`cv2.getPerspectiveTransform`) that projects filters dynamically based on 3D hand orientation.
- 🎨 **13 Exclusive Visual Filters**: Grid Overlay, Duotone, Halftone, RGB Aberration, Thermal IR, Vintage Sepia, Frosted Glass, Cyberpunk Neon, Digital Matrix Code, Retro 8-Bit Pixel Art, Pencil Sketch, and Warhol Pop Art.

---

## 🛠️ Installation & Execution

```powershell
# Clone repository
git clone https://github.com/mircrtierr/Filters.git
cd Filters

# Create & activate environment
py -m venv venv
.\venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

# Run application
py main.py
```

---

## 🎮 Controls & Keyboard Shortcuts

| Key | Action |
|-----|--------|
| **`M`** | Cycle Operating Mode (Portal $\rightarrow$ Slingshot $\rightarrow$ Hybrid) |
| **`F`** | Toggle **TouchDesigner Generative Trails** ON/OFF |
| **`C`** | Clear all active launched holographic orbs & TouchDesigner feedback buffers |
| **`N`** / **`Space`** | Cycle to next AR filter |
| **`P`** | Cycle to previous AR filter |
| **`S`** | Save high-res snapshot to `snapshots/` folder |
| **`H`** | Toggle HUD overlay on/off |
| **`Q`** / **`ESC`** | Quit application |

---

## 📂 Project Structure

```
Filters/
├── main.py                  Main loop, mode manager, HUD overlay & keyboard handlers
├── hand_tracking.py          InertialHandPredictor (Fast Motion), ThreadedWebcamStream, & UniversalHandTracker
├── touchdesigner_engine.py  Feedback TOP decay, Chromatic Shift, & Generative Motion Trails
├── physics.py                SlingshotEngine, JarvisHolographicOrb, & ParticleSystem
├── geometry.py              3D perspective transform, neon rendering, & elastic band visualizer
├── filters.py                Digital image processing engine with 13 visual filters
├── requirements.txt          Dependencies (OpenCV, MediaPipe, NumPy)
└── README.md
```

---

## 📜 License

This project is licensed under the MIT License.
