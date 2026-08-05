# AR Portal Filters (Python 3.14+ Ready) 🚀

A high-performance Augmented Reality (AR) application that generates an interactive 3D spatial portal over live webcam video streams using real-time hand tracking.

Fully compatible with **Python 3.14.6** and **MediaPipe 1.0.0+ Tasks API**, with legacy fallback support for earlier Python versions.

---

## ✨ Features & Enhancements

- 🐍 **Native Python 3.14+ Compatibility**: Full support for `mediapipe.tasks.python.vision.HandLandmarker` with automatic model weights download (`hand_landmarker.task`).
- 🌀 **3D Quad Perspective Warping**: The portal warps and projects visual filters dynamically, adapting to hand rotation, tilt, and 3D spatial depth.
- ⚡ **Energized Neon Effects**: Real-time animated portal border with glowing neon aura and illuminated fingertip control node rings.
- 🎨 **13 Exclusive Visual Filters**:
  1. `Grid Overlay` - Futuristic grid pattern
  2. `Duotone Segmented` - Luminosity-segmented duotone thresholding
  3. `B&W Halftone` - Vintage print halftone dot pattern
  4. `RGB Chromatic Aberration` - Channel shift distortion with CRT TV scanlines
  5. `Thermal IR (Jet)` - Infrared thermal camera simulation
  6. `Vintage Sepia Vignette` - Antique sepia with film grain and vignetting
  7. `Frosted Glass` - Translucent glass blur effect
  8. `Magenta Halftone` - Pastel magenta-pink halftone dots
  9. `Cyberpunk Neon` - Vibrant cyan and magenta edge glow
  10. `Digital Matrix Code` - Cybernetic green rain matrix scan
  11. `Retro 8-Bit Pixel Art` - Classic 8-bit console pixelated rendering
  12. `Pencil Sketch` - High-contrast pencil line art
  13. `Warhol Pop Art` - 4-quadrant Warhol posterization mosaic
- 📊 **Modern HUD Overlay**: Real-time FPS counter, active filter indicator, hand detection state, and closing gesture visual progress bar.
- 📸 **Photo Snapshot Capture**: Instantly save high-resolution snapshots to the `snapshots/` directory.

---

## 🛠️ Requirements & Installation

### Prerequisites
- **Python**: 3.14.6 (or higher / Python 3.10+)
- **Active Webcam**

### Installation Steps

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

---

## 🎮 Usage & Controls

Run the application using Python:

```powershell
py main.py
```

### Gesture Controls
- Raise **both hands** with your **index finger and thumb** extended: the 3D portal will automatically generate between the 4 fingertip corners.
- **Gesture Filter Switch**: Bring your hands closer together (closing gesture) to advance to the next filter. An on-screen orange/cyan progress bar indicates gesture completion.

### Keyboard Shortcuts
| Key | Action |
|-----|--------|
| **`N`** / **`Space`** | Cycle to next filter |
| **`P`** | Cycle to previous filter |
| **`S`** | Save photo snapshot to `snapshots/` folder |
| **`H`** | Toggle HUD overlay on/off |
| **`Q`** / **`ESC`** | Quit application |

---

## 📂 Project Structure

```
Filters/
├── main.py              Application entry point: main execution loop, HUD & keyboard handlers
├── hand_tracking.py      UniversalHandTracker cross-version detector (Tasks & Solutions)
├── geometry.py          3D perspective warping, quad transformation & neon rendering
├── filters.py            Digital image processing engine with 13 visual filters
├── requirements.txt      Project dependencies (OpenCV, MediaPipe, NumPy)
├── hand_landmarker.task  MediaPipe hand landmark model file (auto-downloaded)
├── snapshots/            Saved image snapshot directory
└── README.md
```

---

## 📜 License

This project is licensed under the MIT License.
