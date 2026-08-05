# Jarvis AR Portal & Slingshot Physics System (Python 3.14+ Ready) 🚀

A high-performance Augmented Reality (AR) interactive suite featuring real-time **3D Spatial Portals**, **High-FPS Asynchronous Video Pipeline**, and a **Jarvis Holographic Object Creation & Slingshot ("Lastik") Physics Engine**.

Fully compatible with **Python 3.14.6** and **MediaPipe 1.0.0+ Tasks API**, with legacy fallback support.

---

## ✨ Features & Enhancements

- ⚡ **High-FPS Asynchronous Pipeline (`ThreadedWebcamStream`)**: Non-blocking background thread camera reader that eliminates camera I/O latency, boosting frame rates up to 60-120+ FPS.
- 🎯 **Jarvis Holographic Slingshot ("Lastik") Physics Engine**:
  - **Holographic Object Spawning**: Pinch index & thumb to generate glowing 3D Jarvis energy orbs with rotating concentric wireframe rings.
  - **Elastic Tension & Slingshot Mechanics**: Pull back between your hands to stretch a glowing elastic band ("lastik string") with dynamic color shifts (Green $\rightarrow$ Yellow $\rightarrow$ Red) based on tension power.
  - **Trajectory Predictor**: Displays real-time parabolic flight dots showing projectile path.
  - **Physics & Collisions**: Objects launch with spring velocity, bounce elastically off screen boundaries, experience gravity, and leave glowing particle trails.
  - **Particle Explosion System**: Bursting particle effects triggered on launch and wall impacts.
- 🌀 **3D Quad Perspective AR Portal**: 3D spatial warping (`cv2.getPerspectiveTransform`) that projects filters dynamically based on 3D hand orientation.
- 🎨 **13 Exclusive Visual Filters**: Grid Overlay, Duotone, Halftone, RGB Aberration, Thermal IR, Vintage Sepia, Frosted Glass, Cyberpunk Neon, Digital Matrix Code, Retro 8-Bit Pixel Art, Pencil Sketch, and Warhol Pop Art.
- 🎛️ **3 Operating Modes**:
  1. `Mode 1: AR Portal Filters` (Classic 3D AR portal with gesture filter switching).
  2. `Mode 2: Jarvis Slingshot ('Lastik')` (Holographic energy orb creation & physics launcher).
  3. `Mode 3: Hybrid Portal & Slingshot` (Launch Jarvis holographic objects directly through the 3D AR Portal!).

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

### Slingshot ("Lastik") Gesture Controls
1. Pinch index & thumb on your right hand while positioning your left index fingertip as the anchor.
2. Pull your right hand back to stretch the elastic band and aim the trajectory.
3. Release your pinch to **slingshot the Jarvis orb** into space!

### Keyboard Shortcuts
| Key | Action |
|-----|--------|
| **`M`** | Cycle Operating Mode (Portal $\rightarrow$ Slingshot $\rightarrow$ Hybrid) |
| **`C`** | Clear all active launched holographic orbs & particles |
| **`N`** / **`Space`** | Cycle to next AR filter |
| **`P`** | Cycle to previous AR filter |
| **`S`** | Save high-res snapshot to `snapshots/` folder |
| **`H`** | Toggle HUD overlay on/off |
| **`Q`** / **`ESC`** | Quit application |

---

## 📂 Project Structure

```
Filters/
├── main.py              Main loop, mode manager, HUD overlay & keyboard handlers
├── hand_tracking.py      ThreadedWebcamStream (High-FPS) & UniversalHandTracker
├── physics.py            SlingshotEngine, JarvisHolographicOrb, & ParticleSystem
├── geometry.py          3D perspective transform, neon rendering, & elastic band visualizer
├── filters.py            Digital image processing engine with 13 visual filters
├── requirements.txt      Dependencies (OpenCV, MediaPipe, NumPy)
└── README.md
```

---

## 📜 License

This project is licensed under the MIT License.
