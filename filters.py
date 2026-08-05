import cv2
import numpy as np


def filtro_grid(roi: np.ndarray) -> np.ndarray:
    """Futuristic grid overlay on the image ROI."""
    out = roi.copy()
    h, w = out.shape[:2]
    step = max(15, min(h, w) // 15)
    color = (235, 235, 235)

    overlay = out.copy()
    for x in range(0, w, step):
        cv2.line(overlay, (x, 0), (x, h), color, 1)
    for y in range(0, h, step):
        cv2.line(overlay, (0, y), (w, y), color, 1)

    out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)
    return out


def filtro_1(roi: np.ndarray) -> np.ndarray:
    """Duotone segmented by luminosity thresholds."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    out = np.zeros_like(roi)
    out[gray < 60] = (15, 8, 10)
    out[(gray >= 60) & (gray < 130)] = (118, 30, 214)
    out[(gray >= 130) & (gray < 195)] = (35, 140, 235)
    out[gray >= 195] = (235, 240, 240)
    return out


def filtro_2(roi: np.ndarray) -> np.ndarray:
    """Black and white halftone dot pattern."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h == 0 or w == 0:
        return roi
    cell = 6
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (xx % cell) - cell / 2
    cy = (yy % cell) - cell / 2
    dist_center = np.sqrt(cx ** 2 + cy ** 2)
    radius = (1 - gray / 255.0) * (cell / 1.4)
    dot_mask = dist_center < radius
    out = np.full_like(roi, 245)
    out[dot_mask] = (15, 15, 15)
    return out


def filtro_3(roi: np.ndarray) -> np.ndarray:
    """RGB chromatic aberration with CRT TV scanlines."""
    shift = 6
    b, g, r = cv2.split(roi)
    r_shift = np.roll(r, -shift, axis=1)
    b_shift = np.roll(b, shift, axis=1)
    out = cv2.merge([b_shift, g, r_shift])
    out[::3, :, :] = (out[::3, :, :] * 0.72).astype(np.uint8)
    return out


def filtro_5(roi: np.ndarray) -> np.ndarray:
    """Infrared thermal vision using JET colormap."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def filtro_6(roi: np.ndarray) -> np.ndarray:
    """Vintage sepia style with vignette and photographic film grain."""
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi
    sepia_kernel = np.array(
        [
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ]
    )
    sepia = cv2.transform(roi, sepia_kernel)
    sepia = np.clip(sepia, 0, 255).astype(np.uint8)

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cy, cx = h / 2, w / 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2) or 1.0
    vignette = np.clip(1 - 0.5 * (dist / max_dist), 0, 1)[..., None]

    out = (sepia * vignette).astype(np.uint8)
    noise = np.random.randint(0, 25, out.shape, dtype=np.uint8)
    out = cv2.add(out, noise)
    return out


def filtro_blanco(roi: np.ndarray) -> np.ndarray:
    """Translucent frosted glass blur effect."""
    blurred = cv2.GaussianBlur(roi, (35, 35), 0)
    white = np.full_like(roi, 255)
    out = cv2.addWeighted(blurred, 0.55, white, 0.45, 0)
    return out


def filtro_rosa(roi: np.ndarray) -> np.ndarray:
    """Halftone dot pattern in pastel magenta-pink duotone."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h == 0 or w == 0:
        return roi
    cell = 5
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (xx % cell) - cell / 2
    cy = (yy % cell) - cell / 2
    dist_center = np.sqrt(cx ** 2 + cy ** 2)
    radius = (1 - gray / 255.0) * (cell / 1.3)
    dot_mask = dist_center < radius

    out = np.full_like(roi, (215, 190, 245))
    out[dot_mask] = (55, 20, 130)
    return out


def filtro_cyberpunk(roi: np.ndarray) -> np.ndarray:
    """Cyberpunk Neon: Glowing cyan/magenta edges with high contrast."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges_blur = cv2.GaussianBlur(edges, (7, 7), 0)

    # Dark base with boosted contrast
    dark = cv2.convertScaleAbs(roi, alpha=1.2, beta=-30)

    # Neon glow overlay (cyan + magenta)
    neon = np.zeros_like(roi)
    neon[edges_blur > 30] = (255, 230, 0)   # Cyan on edges
    neon[edges > 100] = (255, 0, 220)        # Vibrant magenta on strong edges

    out = cv2.addWeighted(dark, 0.7, neon, 0.8, 0)
    return out


def filtro_matrix(roi: np.ndarray) -> np.ndarray:
    """Digital Matrix Code: Cybernetic green spectrum with scanlines."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h == 0 or w == 0:
        return roi

    # Map to green matrix channels
    matrix = np.zeros_like(roi)
    matrix[:, :, 1] = cv2.equalizeHist(gray)  # Dominant G channel
    matrix[:, :, 0] = (gray * 0.15).astype(np.uint8) # Subtle B channel

    # Vertical & horizontal scanlines
    scan = np.ones((h, w), dtype=np.float32)
    scan[::4, :] = 0.6
    matrix = (matrix * scan[:, :, None]).astype(np.uint8)
    return matrix


def filtro_pixel_art(roi: np.ndarray) -> np.ndarray:
    """Retro 8-Bit Pixel Art: Low-resolution pixelated rendering."""
    h, w = roi.shape[:2]
    if h <= 10 or w <= 10:
        return roi
    factor = 12
    small = cv2.resize(roi, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_NEAREST)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    # Color palette quantization
    quantized = (pixelated // 32) * 32
    return quantized.astype(np.uint8)


def filtro_sketch(roi: np.ndarray) -> np.ndarray:
    """Pencil Sketch: High-contrast pencil contour drawing."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    inv_gray = 255 - gray
    blurred = cv2.GaussianBlur(inv_gray, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def filtro_pop_art(roi: np.ndarray) -> np.ndarray:
    """Warhol Pop Art: 4-quadrant mosaic with contrasting color palettes."""
    h, w = roi.shape[:2]
    if h < 4 or w < 4:
        return roi

    half_h, half_w = h // 2, w // 2
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    q1 = cv2.applyColorMap(gray[:half_h, :half_w], cv2.COLORMAP_INFERNO)
    q2 = cv2.applyColorMap(gray[:half_h, half_w:], cv2.COLORMAP_OCEAN)
    q3 = cv2.applyColorMap(gray[half_h:, :half_w], cv2.COLORMAP_PLASMA)
    q4 = cv2.applyColorMap(gray[half_h:, half_w:], cv2.COLORMAP_RAINBOW)

    top = np.hstack([q1, q2])
    bottom = np.hstack([q3, q4])
    out = np.vstack([top, bottom])

    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h))
    return out


FILTROS = [
    filtro_grid,
    filtro_1,
    filtro_2,
    filtro_3,
    filtro_5,
    filtro_6,
    filtro_blanco,
    filtro_rosa,
    filtro_cyberpunk,
    filtro_matrix,
    filtro_pixel_art,
    filtro_sketch,
    filtro_pop_art,
]

FILTRO_NAMES = [
    "Grid Overlay",
    "Duotone Segmented",
    "B&W Halftone",
    "RGB Chromatic Aberration",
    "Thermal IR (Jet)",
    "Vintage Sepia Vignette",
    "Frosted Glass",
    "Magenta Halftone",
    "Cyberpunk Neon",
    "Digital Matrix Code",
    "Retro 8-Bit Pixel Art",
    "Pencil Sketch",
    "Warhol Pop Art",
]