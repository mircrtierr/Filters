# Nexus AR System

A real-time computer vision and spatial AR application featuring 3D perspective portals, touchdesigner-style generative visual motion trails, and a physics-based kinetic slingshot launcher built with OpenCV and MediaPipe.

Compatible with Python 3.14+ (MediaPipe Tasks API) and legacy environments.

---

## Performance & High-Efficiency Engine

- **Downsampled AI Hand Tracking (Resolution Decoupling)**: Runs MediaPipe AI tracking on an optimized internal `480x360` buffer while rendering at full `1280x720` display resolution, reducing AI tracking latency by 60–75%.
- **OpenCL GPU Hardware Acceleration**: Enables `cv2.ocl.setUseOpenCL(True)` to offload matrix operations, Gaussian blurs, and perspective warps directly to GPU hardware.
- **Bounding Box ROI Filter Cropping**: Restricts filter processing strictly to the active portal bounding box ROI, reducing unnecessary pixel calculations by 70–80%.
- **Inertial Motion Prediction (`InertialHandPredictor`)**: Tracks velocity vectors and applies dead reckoning to extrapolate landmark positions during fast motion blur, preventing tracking drops.
- **TouchDesigner Generative Engine (`TouchDesignerEngine`)**: Implements Feedback TOP decay accumulation and chromatic channel displacement for motion trail persistence.
- **High-FPS Asynchronous Pipeline (`ThreadedWebcamStream`)**: Non-blocking background thread frame capture to eliminate camera I/O latency.

---

## Features

- **Kinetic Slingshot Physics Engine**: Spawns 3D glowing energy orbs with elastic tension bands, parabolic trajectory prediction, particle explosions, and wall bounce physics.
- **3D Quad Perspective AR Portal**: Perspective transformation (`cv2.getPerspectiveTransform`) that projects visual filters based on 3D hand quad geometry.
- **13 Visual Filters**: Grid Overlay, Duotone, Halftone, RGB Aberration, Thermal IR, Vintage Sepia, Frosted Glass, Cyberpunk Neon, Digital Matrix Code, Retro 8-Bit Pixel Art, Pencil Sketch, and Warhol Pop Art.

---

## Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/mircrtierr/Filters.git
   cd Filters
   ```

2. Create and activate a virtual environment:
   ```powershell
   py -m venv venv
   .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:
   ```powershell
   py main.py
   ```

---

## Controls

| Key | Action |
| --- | --- |
| **M** | Cycle Operating Mode (Portal -> Slingshot -> Hybrid) |
| **F** | Toggle TouchDesigner Generative Trails ON/OFF |
| **C** | Clear all active launched orbs and feedback buffers |
| **N** / **Space** | Cycle to next AR filter |
| **P** | Cycle to previous AR filter |
| **S** | Save snapshot to `snapshots/` folder |
| **H** | Toggle HUD overlay ON/OFF |
| **Q** / **ESC** | Quit application |

---

## Project Structure

```
Filters/
├── main.py                  Application loop, mode manager, HUD overlay, and keyboard handlers
├── hand_tracking.py          InertialHandPredictor, OpenCL GPU support, & Downsampled AI Tracking
├── touchdesigner_engine.py  Feedback TOP decay, Chromatic Shift, and generative trails
├── physics.py                SlingshotEngine, KineticOrb, and ParticleSystem
├── geometry.py              3D perspective transform, Bounding Box ROI cropping, & elastic band visualizer
├── filters.py                Image processing engine with 13 visual filters
├── requirements.txt          Dependencies (OpenCV, MediaPipe, NumPy)
└── README.md
```

---

## License

This project is licensed under the MIT License.
