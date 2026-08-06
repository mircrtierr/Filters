import time
import math
import random
import cv2
import numpy as np


class Particle:
    def __init__(self, x, y, vx, vy, color=(0, 230, 255), radius=4, life=1.0):
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.color = color
        self.radius = radius
        self.life = float(life)
        self.max_life = float(life)

    def update(self, dt=0.033):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 150.0 * dt  # Gravity on particles
        self.vx *= 0.96        # Air resistance
        self.vy *= 0.96
        self.life -= dt

    def draw(self, frame):
        if self.life <= 0:
            return
        alpha = max(0.0, min(1.0, self.life / self.max_life))
        r = max(1, int(self.radius * alpha))
        ix, iy = int(self.x), int(self.y)
        h, w = frame.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            cv2.circle(frame, (ix, iy), r, self.color, -1, cv2.LINE_AA)


class ParticleSystem:
    def __init__(self):
        self.particles = []

    def explode(self, x, y, count=30, color=(0, 230, 255)):
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(80, 450)
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed
            radius = random.uniform(2, 6)
            life = random.uniform(0.4, 0.9)
            p_color = color if random.random() > 0.3 else (255, 255, 255)
            self.particles.append(Particle(x, y, vx, vy, p_color, radius, life))

    def emit_trail(self, x, y, color=(0, 200, 255)):
        for _ in range(2):
            vx = random.uniform(-30, 30)
            vy = random.uniform(-30, 30)
            self.particles.append(Particle(x, y, vx, vy, color, radius=3, life=0.3))

    def update_and_render(self, frame, dt=0.033):
        alive_particles = []
        for p in self.particles:
            p.update(dt)
            if p.life > 0:
                p.draw(frame)
                alive_particles.append(p)
        self.particles = alive_particles


class KineticOrb:
    """
    3D Kinetic Holographic Energy Orb with concentric wireframe rings and dynamic trail particles.
    """
    def __init__(self, x, y, vx=0.0, vy=0.0, radius=22):
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.radius = radius
        self.trail_history = []
        self.is_active = True
        self.bounces = 0
        self.max_bounces = 6
        self.life = 8.0  # Seconds before despawning

    def update(self, frame_w, frame_h, particle_system, dt=0.033):
        if not self.is_active:
            return

        self.life -= dt
        if self.life <= 0:
            self.is_active = False
            return

        # Store trail history
        self.trail_history.append((int(self.x), int(self.y)))
        if len(self.trail_history) > 15:
            self.trail_history.pop(0)

        # Emit particle energy trail
        if random.random() < 0.6:
            particle_system.emit_trail(self.x, self.y, (255, 200, 0))

        # Physics movement & gravity
        gravity = 400.0
        self.vy += gravity * dt

        self.x += self.vx * dt
        self.y += self.vy * dt

        # Wall collisions and elastic bounces
        restitution = 0.78
        hit_wall = False

        # Left/Right walls
        if self.x - self.radius < 0:
            self.x = self.radius
            self.vx = -self.vx * restitution
            hit_wall = True
        elif self.x + self.radius > frame_w:
            self.x = frame_w - self.radius
            self.vx = -self.vx * restitution
            hit_wall = True

        # Top/Bottom walls
        if self.y - self.radius < 0:
            self.y = self.radius
            self.vy = -self.vy * restitution
            hit_wall = True
        elif self.y + self.radius > frame_h:
            self.y = frame_h - self.radius
            self.vy = -self.vy * restitution
            hit_wall = True

        if hit_wall:
            self.bounces += 1
            particle_system.explode(self.x, self.y, count=18, color=(0, 230, 255))
            if self.bounces >= self.max_bounces:
                self.is_active = False

    def draw(self, frame, time_sec):
        if not self.is_active:
            return

        ix, iy = int(self.x), int(self.y)

        # 1. Motion trail
        for idx, (tx, ty) in enumerate(self.trail_history):
            alpha = (idx + 1) / len(self.trail_history)
            r = int(self.radius * 0.4 * alpha)
            cv2.circle(frame, (tx, ty), max(1, r), (255, 180, 0), -1, cv2.LINE_AA)

        # 2. Outer glowing aura
        cv2.circle(frame, (ix, iy), self.radius + 6, (255, 200, 50), 2, cv2.LINE_AA)
        cv2.circle(frame, (ix, iy), self.radius + 2, (0, 230, 255), 1, cv2.LINE_AA)

        # 3. Concentric 3D Rotating Rings
        angle1 = time_sec * 4.0
        angle2 = -time_sec * 6.0

        # Ring 1
        axis1 = (int(self.radius * math.cos(angle1)), int(self.radius * 0.5))
        cv2.ellipse(frame, (ix, iy), (self.radius, max(4, abs(axis1[1]))), int(math.degrees(angle1)), 0, 360, (0, 255, 255), 1, cv2.LINE_AA)

        # Ring 2
        cv2.ellipse(frame, (ix, iy), (self.radius, max(4, int(self.radius * 0.4))), int(math.degrees(angle2)), 0, 360, (255, 0, 220), 1, cv2.LINE_AA)

        # Inner solid glowing core
        cv2.circle(frame, (ix, iy), 6, (255, 255, 255), -1, cv2.LINE_AA)


# Compatibility alias
JarvisHolographicOrb = KineticOrb


class SlingshotEngine:
    def __init__(self):
        self.is_aiming = False
        self.anchor_pt = None   # (x, y) Base anchor position
        self.pull_pt = None     # (x, y) Pulled back position
        self.launched_orbs = []
        self.particle_system = ParticleSystem()
        self.stiffness = 5.2    # Slingshot velocity scale multiplier

    def start_aim(self, anchor_x, anchor_y, pull_x, pull_y):
        self.is_aiming = True
        self.anchor_pt = (float(anchor_x), float(anchor_y))
        self.pull_pt = (float(pull_x), float(pull_y))

    def update_aim(self, pull_x, pull_y):
        if self.is_aiming:
            self.pull_pt = (float(pull_x), float(pull_y))

    def fire(self):
        if not self.is_aiming or self.anchor_pt is None or self.pull_pt is None:
            self.is_aiming = False
            return None

        # Vector from pull point to anchor point (launch direction)
        dx = self.anchor_pt[0] - self.pull_pt[0]
        dy = self.anchor_pt[1] - self.pull_pt[1]
        dist = math.hypot(dx, dy)

        if dist < 20:  # Minimum stretch to launch
            self.is_aiming = False
            return None

        vx = dx * self.stiffness
        vy = dy * self.stiffness

        # Spawn new Kinetic Orb at launch position
        orb = KineticOrb(self.anchor_pt[0], self.anchor_pt[1], vx, vy)
        self.launched_orbs.append(orb)

        # Trigger launch particle burst
        self.particle_system.explode(self.anchor_pt[0], self.anchor_pt[1], count=40, color=(0, 255, 255))

        self.is_aiming = False
        return orb

    def get_tension_info(self):
        if not self.is_aiming or self.anchor_pt is None or self.pull_pt is None:
            return 0.0, (0, 255, 0)
        dx = self.anchor_pt[0] - self.pull_pt[0]
        dy = self.anchor_pt[1] - self.pull_pt[1]
        dist = math.hypot(dx, dy)

        # Tension ratio (0.0 to 1.0)
        max_dist = 280.0
        ratio = min(1.0, dist / max_dist)

        # Tension color shift: Green (low) -> Yellow (mid) -> Red (high)
        if ratio < 0.5:
            g = 255
            r = int((ratio / 0.5) * 255)
            b = 0
        else:
            r = 255
            g = int((1.0 - (ratio - 0.5) / 0.5) * 255)
            b = 0

        return ratio, (b, g, r)

    def compute_trajectory_points(self, num_points=12, dt_step=0.04):
        if not self.is_aiming or self.anchor_pt is None or self.pull_pt is None:
            return []

        dx = self.anchor_pt[0] - self.pull_pt[0]
        dy = self.anchor_pt[1] - self.pull_pt[1]
        vx = dx * self.stiffness
        vy = dy * self.stiffness

        points = []
        curr_x, curr_y = self.anchor_pt[0], self.anchor_pt[1]
        gravity = 400.0

        for _ in range(num_points):
            points.append((int(curr_x), int(curr_y)))
            vy += gravity * dt_step
            curr_x += vx * dt_step
            curr_y += vy * dt_step

        return points

    def update_and_render(self, frame, time_sec, dt=0.033):
        # 1. Update and render particles
        self.particle_system.update_and_render(frame, dt)

        # 2. Update and render active launched orbs
        h, w = frame.shape[:2]
        active_orbs = []
        for orb in self.launched_orbs:
            orb.update(w, h, self.particle_system, dt)
            if orb.is_active:
                orb.draw(frame, time_sec)
                active_orbs.append(orb)
        self.launched_orbs = active_orbs

    def clear(self):
        self.launched_orbs.clear()
        self.particle_system.particles.clear()
