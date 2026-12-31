from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame

import lily_bouquet as lb
import lily_bouquet_live as live


TARGET_FPS = 30
SPIN_SPEED = 14.0
YEAR_TEXT = "Happy New Year Muy Dearest Dhaine"
SUB_TEXT = "Wishing you joy, peace & new blooms."
MUSIC_FILE = "envelope_music.mp3"
MUSIC_TITLE = "The 1975 - fallingforyou"
MUSIC_VOLUME = 0.78

# Edit your personal note inside the envelope right here:
LETTER_TO = "Happy New Year, Muy Dearest Dhaine!"
LETTER_PARAGRAPHS = (
    "I know this year hasn't been kind to you. Ang daming nangyari, ang daming struggles, "
    "and I know there were silent battles behind that smile and jolly energy of yours. "
    "But you're someone who doesn't easily give up, and that's one of the things I admire "
    "so much about you. You're brave and independent, but I like it even more when you let "
    "yourself depend on me. You're more than enough for me, to the point na handa akong "
    "gawin ang lahat just to keep you by my side.",
    "For almost six years, ang dami na nating pinagdaanan. Minsan na rin nating naisip "
    "na baka hindi talaga tayo para sa isa't isa. But even after everything we've been "
    "through, hindi pa rin tayo sumuko. We always found a way to get back to each other. "
    "All those things we've been trying to figure out together mean so much to me. Every "
    "experience, every lesson, and every challenge has become part of the story we've "
    "built together. And right now, I still can't believe na ikaw pa rin ang makakasama "
    "ko sa pagsalubong sa bagong taon.",
    "My life has been so much happier ever since you became part of it. I realized na "
    "mas naging madali ang lahat because I have you. Kapag nandiyan ka, parang kompleto "
    "na agad ang araw ko. I don't know how you do it, pero whenever I'm with you, "
    "everything just feels better. I'm really grateful na ikaw pa rin. I don't want "
    "anyone else but you. Please stay with me forever. Pagdating sa pagmamahal mo, wala "
    "na talaga akong mahihiling pa. You are my \"Isa lang.\"",
    "I love you so much, babyy! Here's to more Christmas and New Year celebrations with you!",
)
LETTER_SIGN = "— your baby"
LETTER_TYPING_CPS = 95.0

# 5-color Sapphire / Midnight Navy palette from user image
#   #2078CF  #0E4EB2  #011F65  #020C47  #000521
SKY_VOID = (0, 5, 33)        # #000521 — abyssal midnight navy
SKY_OCEAN = (2, 12, 71)      # #020C47 — dark indigo navy
SKY_DEEP = (1, 31, 101)      # #011F65 — deep royal navy
SKY_MID = (14, 78, 178)      # #0E4EB2 — rich cobalt blue
SKY_AIR = (32, 120, 207)     # #2078CF — vibrant sapphire blue
# Soft lifted tints along the same sapphire hue for petal highlights & text readability
SKY_ICE = (92, 162, 232)
SKY_FROST = (188, 220, 250)

SKY_OVERRIDES: dict[str, tuple[int, int, int]] = {
    "BACKGROUND": SKY_VOID,
    "LILY_WHITE": SKY_FROST,
    "LILY_PINK": SKY_AIR,
    "LILY_DEEP": SKY_MID,
    "LILY_SPOT": SKY_VOID,
    "LILY_THROAT": SKY_ICE,
    "PETAL_SHADOW": SKY_DEEP,
    "FILAMENT_COLOR": SKY_FROST,
    "ANTHER_COLOR": SKY_OCEAN,
    "STIGMA_COLOR": SKY_MID,
    "ROSE_PINK": SKY_AIR,
    "ROSE_PINK_DARK": SKY_DEEP,
    "ROSE_CREAM": SKY_ICE,
    "ROSE_CREAM_DARK": SKY_MID,
    "LEAF_LIGHT": SKY_MID,
    "LEAF_DARK": SKY_OCEAN,
    "PAPER_LIGHT": SKY_AIR,
    "PAPER_DARK": SKY_DEEP,
    "RIBBON_LIGHT": SKY_FROST,
    "RIBBON_DARK": SKY_MID,
    "MORPHO_LIGHT": SKY_FROST,
    "MORPHO_BLUE": SKY_AIR,
    "MORPHO_EDGE": SKY_OCEAN,
}

# Name, 3x3 RGB transform matrix, additive bias, sky accent color, headline color
THEMES: tuple[tuple[str, np.ndarray, np.ndarray, tuple[int, int, int], tuple[int, int, int]], ...] = (
    (
        "Sapphire",
        np.eye(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        SKY_AIR,
        SKY_FROST,
    ),
    (
        "Golden Sunset",
        np.array([
            [1.08, 0.14, 0.00],
            [0.08, 0.88, 0.06],
            [0.02, 0.08, 0.62],
        ], dtype=np.float32),
        np.array([10.0, 4.0, -4.0], dtype=np.float32),
        (255, 198, 120),
        (255, 224, 148),
    ),
    (
        "Midnight Lavender",
        np.array([
            [0.78, 0.10, 0.30],
            [0.06, 0.72, 0.24],
            [0.24, 0.18, 0.92],
        ], dtype=np.float32),
        np.array([6.0, 2.0, 18.0], dtype=np.float32),
        (214, 196, 255),
        (232, 218, 255),
    ),
    (
        "Retro Emerald",
        np.array([
            [0.06, 0.18, 0.04],
            [0.30, 0.88, 0.16],
            [0.08, 0.32, 0.18],
        ], dtype=np.float32),
        np.array([0.0, 6.0, 2.0], dtype=np.float32),
        (140, 255, 186),
        (182, 255, 208),
    ),
)

FIREWORK_PALETTES = (
    (SKY_FROST, SKY_AIR),
    (SKY_ICE, SKY_MID),
    (SKY_FROST, SKY_ICE),
    (SKY_AIR, SKY_MID),
)


def butterfly2_motion(t: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Smaller companion butterfly fluttering on the opposite side of the crown."""
    orbit_t = t * 0.62 + 2.4
    pos = np.array([
        -1.35 + 0.62 * math.sin(orbit_t),
        2.32 + 0.30 * math.sin(orbit_t * 1.5 + 1.1),
        1.15 + 0.50 * math.cos(orbit_t * 1.8),
    ])
    vel = np.array([
        0.62 * 0.62 * math.cos(orbit_t),
        0.30 * 0.62 * 1.5 * math.cos(orbit_t * 1.5 + 1.1),
        -0.50 * 0.62 * 1.8 * math.sin(orbit_t * 1.8),
    ])
    base_heading = np.array([-0.82, -0.10, -0.56], dtype=np.float64)
    heading = lb.normalize(base_heading * 0.45 + lb.normalize(vel) * 0.55)
    burst = 0.55 + 0.45 * math.sin(t * 1.15 + 1.7)
    wings_deg = -4.0 + math.sin(t * 14.0 + 0.8) * (36.0 * burst + 12.0)
    return wings_deg, heading, pos


class NewYearScene(live.LiveScene):
    """Adds a second companion butterfly and dynamic cursor lighting."""

    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        saved = {name: getattr(lb, name) for name in SKY_OVERRIDES}
        try:
            for name, color in SKY_OVERRIDES.items():
                setattr(lb, name, color)
            super().__init__(width, height, cell_w, cell_h)
        finally:
            for name, color in saved.items():
                setattr(lb, name, color)
        self.petal_shadow = lb.rgb(SKY_MID) / 255.0
        self.key_light = lb.KEY_LIGHT.astype(np.float32).copy()
        self.butterfly2_start = len(self.color)
        if self.butterfly:
            # Give the smaller companion butterfly a warm champagne-gold contrast against the blue blooms
            b_col = self.butterfly.color.copy()
            gold_tint = np.array([1.12, 0.90, 0.56], dtype=np.float32)
            b_col = np.clip(b_col[:, ::-1] * gold_tint + np.array([28, 14, 0], np.float32), 0, 255)
            self.color = np.concatenate([self.color, b_col.astype(np.float32)])
            self.material = np.concatenate([self.material, self.butterfly.material.copy()])

    def _butterfly_pose_scaled(
        self, wings_deg: float, heading: np.ndarray, at: np.ndarray, scale: float
    ) -> tuple[np.ndarray, np.ndarray]:
        wings = math.radians(wings_deg)
        c, s = math.cos(wings), math.sin(wings)
        x, z = self.butterfly.wing.T * scale
        right = np.stack([x * c, x * s, z], axis=1)
        pos = np.concatenate([right, right * (-1, 1, 1), self.butterfly.body * scale])
        nrm = np.concatenate([
            np.tile([-s, c, 0.0], (len(x), 1)),
            np.tile([s, c, 0.0], (len(x), 1)),
            self.butterfly.body_n,
        ])
        ahead = lb.normalize(np.asarray(heading, dtype=np.float64))
        ref = np.array([-0.15, 1.0, 0.75], dtype=np.float64)
        side_raw = np.cross(ref, ahead)
        if np.linalg.norm(side_raw) < 1e-4:
            side_raw = np.cross(np.array([0.0, 0.0, 1.0]), ahead)
        side = lb.normalize(side_raw)
        frame = np.stack([side, np.cross(ahead, side), ahead])
        return pos @ frame + at, nrm @ frame

    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        view = lb.normalize(np.array([0.0, 0.0, lb.CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        key = nrm @ self.key_light
        diffuse = np.maximum((key + 0.35) / 1.35, 0.0)
        rim = np.maximum(nrm @ lb.RIM_LIGHT, 0.0) * (1.0 - np.abs(facing)) ** 2
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, lb.normalize(self.key_light + view)), 0.0)
        material = self.material[ids]
        shine = np.array([0, 0.13, 0.25, 0.04, 0.12, 0.10, 0.38, 0.30, 0.20])[material]
        ambient = np.array([0, 0.50, 0.54, 0.46, 0.38, 0.60, 0.58, 0.66, 0.62])[material]
        light = ambient + (1.10 - ambient) * diffuse + 0.30 * rim
        color = self.color[ids] * light[:, None]
        petal = (material == lb.LILY_M) | (material == lb.DEW_M)
        shadow = np.clip(1.05 - light[petal], 0.0, 0.5) * 2.0
        color[petal] *= 1.0 + shadow[:, None] * (self.petal_shadow - 1.0)
        color += (255.0 * shine * mirror ** 24)[:, None]
        glint = np.where(material == lb.DEW_M, lb.smoothstep(0.89, 0.985, mirror), 0.0)
        return color, glint

    def render_newyear(
        self,
        yaw_deg: float,
        tilt_deg: float,
        view_width: float,
        bloom: np.ndarray,
        b1: tuple[float, np.ndarray, np.ndarray],
        b2: tuple[float, np.ndarray, np.ndarray],
        key_light: np.ndarray,
        twinkle_t: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.focal = self.width * lb.CAMERA_DISTANCE / view_width
        self.lilies.bloom = bloom
        self.key_light = key_light.astype(np.float32)

        yaw = math.radians(yaw_deg)
        tilt = math.radians(tilt_deg)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        view = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        turn = (view @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)
        curves = self.lilies.curves()

        ids = self._select(turn)
        fly_pos = fly_nrm = None
        if self.butterfly:
            p1, n1 = (a @ view.T for a in self._butterfly_pose_scaled(*b1, 1.0))
            p2, n2 = (a @ view.T for a in self._butterfly_pose_scaled(*b2, 0.62))
            fly_pos = np.concatenate([p1, p2])
            fly_nrm = np.concatenate([n1, n2])
            ids = np.concatenate([ids, np.arange(self.bouquet, len(self.color))])
        lilies = self.lilies

        def place(part: np.ndarray):
            pos = self._gather(part, self.pos, lilies.petal_positions, lilies.stamen_positions, fly_pos, curves, turn)
            screen_x, screen_y, depth = self._project(pos)
            col = np.floor(screen_x / self.cell_w).astype(np.int64)
            row = np.floor(screen_y / self.cell_h).astype(np.int64)
            shown = np.flatnonzero((col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows))
            return part[shown], pos[shown], row[shown] * self.cols + col[shown], depth[shown]

        def light(part: np.ndarray, pos: np.ndarray):
            nrm = self._gather(part, self.nrm, lilies.petal_normals, lilies.stamen_normals, fly_nrm, curves, turn)
            return self._shade(part, pos, nrm)

        ids, pos, cell, d = self._spread(place, ids)
        total = self.rows * self.cols
        near = np.full(total, np.inf, np.float32)
        np.minimum.at(near, cell, d)
        front = d <= near[cell] + 0.040
        ids, pos, cell, d = ids[front], pos[front], cell[front], d[front]
        shade, glint = self._spread(light, ids, pos)
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        sparkle = np.zeros(total, dtype=np.float32)
        np.maximum.at(sparkle, cell[glint > 0.2], glint[glint > 0.2])
        material = np.zeros(total, np.int64)
        first = d == near[cell]
        material[cell[first]] = self.material[ids[first]]
        material[sparkle > 0.45] = lb.DEW_M

        shape = (self.rows, self.cols)
        color = color.reshape(*shape, 3) * self._contact(near.reshape(shape))[..., None] * lb.BRIGHTNESS

        dew_mask = material.reshape(shape) == lb.DEW_M
        if np.any(dew_mask):
            rr, cc = np.nonzero(dew_mask)
            pulse = 0.5 + 0.5 * np.sin(twinkle_t * 4.2 + rr * 1.7 + cc * 2.9)
            extra = np.where(pulse > 0.84, (pulse - 0.84) / 0.16 * 0.72, 0.0)
            sparkle_grid = sparkle.reshape(shape).copy()
            sparkle_grid[rr, cc] = np.maximum(sparkle_grid[rr, cc], extra)
        else:
            sparkle_grid = sparkle.reshape(shape)

        color = lb.mix(color, lb.rgb((255, 255, 255)), np.minimum(sparkle_grid, 1.0))
        material = material.reshape(shape)
        self._close_gaps(near.reshape(shape), color, material)
        return np.clip(color, 0, 255), material


class FallingPetals:
    """Delicate sky-blue and frost-white ASCII petals drifting down behind the bouquet."""

    GLYPHS = ("~", ")", "(", "·", ";")
    COLORS = (SKY_FROST, SKY_ICE, SKY_AIR, SKY_MID)

    def __init__(self, width: int, height: int, font: pygame.font.Font, count: int = 18):
        self.width = width
        self.height = height
        rng = np.random.default_rng(2027)
        self.x = rng.uniform(0.02, 0.98, count) * width
        self.y = rng.uniform(0.0, 1.0, count) * height
        self.speed_y = rng.uniform(22.0, 48.0, count)
        self.drift_x = rng.uniform(-10.0, 12.0, count)
        self.sway_amp = rng.uniform(12.0, 30.0, count)
        self.sway_freq = rng.uniform(0.6, 1.3, count)
        self.phase = rng.uniform(0.0, math.tau, count)
        self.glyphs = [
            font.render(self.GLYPHS[i % len(self.GLYPHS)], True, self.COLORS[i % len(self.COLORS)])
            for i in range(count)
        ]

    def draw(self, surface: pygame.Surface, t: float) -> None:
        for i, glyph in enumerate(self.glyphs):
            y = (self.y[i] + t * self.speed_y[i]) % (self.height + 20) - 10
            x = (self.x[i] + t * self.drift_x[i] + math.sin(t * self.sway_freq[i] + self.phase[i]) * self.sway_amp[i]) % self.width
            alpha = int(120 + 60 * math.sin(t * 1.4 + self.phase[i]))
            glyph.set_alpha(max(40, min(190, alpha)))
            surface.blit(glyph, (int(x), int(y)))


class Fireflies:
    """Soft golden fireflies gently pulsing around the bouquet crown."""

    def __init__(self, width: int, height: int, font: pygame.font.Font, count: int = 12):
        self.width = width
        self.height = height
        rng = np.random.default_rng(99)
        self.cx = rng.uniform(0.14, 0.86, count) * width
        self.cy = rng.uniform(0.20, 0.66, count) * height
        self.rx = rng.uniform(14.0, 34.0, count)
        self.ry = rng.uniform(10.0, 24.0, count)
        self.freq = rng.uniform(0.5, 1.1, count)
        self.phase = rng.uniform(0.0, math.tau, count)
        self.pulse_freq = rng.uniform(1.8, 3.4, count)
        self.glyph = font.render("o", True, (255, 228, 134))
        self.core = font.render("*", True, (255, 248, 212))

    def draw(self, surface: pygame.Surface, t: float) -> None:
        for i in range(len(self.cx)):
            p = 0.5 + 0.5 * math.sin(t * self.pulse_freq[i] + self.phase[i])
            if p < 0.25:
                continue
            x = self.cx[i] + math.sin(t * self.freq[i] + self.phase[i]) * self.rx[i]
            y = self.cy[i] + math.cos(t * self.freq[i] * 1.2 + self.phase[i]) * self.ry[i]
            glow = int(175 * p)
            self.glyph.set_alpha(glow // 2)
            self.core.set_alpha(glow)
            surface.blit(self.glyph, (int(x), int(y)))
            surface.blit(self.core, (int(x), int(y)))


class Fireworks:
    """Tasteful ASCII starburst fireworks in the dark sky above the bouquet."""

    def __init__(self, width: int, height: int, font: pygame.font.Font):
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(2026)
        self.bursts: list[dict] = []
        self.next_burst = 0.45
        self.spark_chars = {
            color: [font.render(ch, True, color) for ch in ("*", "+", "·", ".")]
            for pair in FIREWORK_PALETTES
            for color in pair
        }

    def spawn(self, t: float, x_frac: float | None = None, y_frac: float | None = None) -> None:
        cx = (self.rng.uniform(0.14, 0.86) if x_frac is None else x_frac) * self.width
        cy = (self.rng.uniform(0.08, 0.30) if y_frac is None else y_frac) * self.height
        palette = FIREWORK_PALETTES[int(self.rng.integers(0, len(FIREWORK_PALETTES)))]
        n = int(self.rng.integers(22, 32))
        angles = np.linspace(0, math.tau, n, endpoint=False) + self.rng.uniform(-0.1, 0.1, n)
        speeds = self.rng.uniform(42.0, 108.0, n) * (self.width / 535.0)
        self.bursts.append({
            "t0": t,
            "life": float(self.rng.uniform(1.35, 1.95)),
            "cx": cx,
            "cy": cy,
            "vx": np.cos(angles) * speeds,
            "vy": np.sin(angles) * speeds,
            "palette": palette,
        })

    def update_and_draw(self, surface: pygame.Surface, t: float, enabled: bool) -> None:
        if enabled and t >= self.next_burst:
            self.spawn(t)
            self.next_burst = t + float(self.rng.uniform(1.5, 2.5))
        alive: list[dict] = []
        for b in self.bursts:
            age = t - b["t0"]
            if 0.0 <= age < b["life"]:
                alive.append(b)
                q = age / b["life"]
                # Smooth exponential drag and light gravity
                drag = (1.0 - math.exp(-age * 2.4)) / 2.4
                fade = (1.0 - q) ** 1.35
                glyph_idx = min(3, int(q * 3.8))
                for k in range(len(b["vx"])):
                    px = b["cx"] + b["vx"][k] * drag
                    py = b["cy"] + b["vy"][k] * drag + 28.0 * age * age
                    if 0 <= px < self.width and 0 <= py < self.height:
                        col = b["palette"][k % 2]
                        g = self.spark_chars[col][glyph_idx]
                        g.set_alpha(int(215 * fade))
                        surface.blit(g, (int(px), int(py)))
        self.bursts = alive


class EnvelopeLetter:
    """Interactive sealed envelope with smooth flap-open & sliding serif letter card."""

    def __init__(self, width: int, height: int, k: float):
        self.width = width
        self.height = height
        self.k = k
        self.label_font = lb.load_font(max(10, round(18 * k)), bold=True)
        self.hint_font = lb.load_font(max(10, round(17 * k)), bold=False)

        # Romantic serif font for the letter stationery (falls back cleanly if unavailable)
        serif_path = pygame.font.match_font("georgia,palatinolinotype,timesnewroman,serif")
        serif_bold = pygame.font.match_font("georgia,palatinolinotype,timesnewroman,serif", bold=True)
        self.to_font = pygame.font.Font(serif_bold, max(16, round(36 * k)))
        self.body_font = pygame.font.Font(serif_path, max(13, round(26.5 * k)))
        self.sign_font = pygame.font.Font(serif_bold, max(13, round(28 * k)))

        # Compact floating badge position (bottom-right, clear of bouquet & HUD)
        margin = round(lb.HUD_MARGIN * k)
        bw = max(56, round(112 * k))
        bh = round(bw * 0.66)
        self.badge_size = (bw, bh)
        self.badge_x = width - margin - bw
        self.badge_y = height - margin - round(155 * k) - bh

        # Reusable translucent veil surface
        self.veil = pygame.Surface((width, height), pygame.SRCALPHA)

        # Precompute word-wrapped lines for crisp, zero-clipping rendering
        self.env_w = round(self.width * 0.86)
        self.env_h = round(self.env_w * 0.43)
        self.card_w = round(self.env_w * 0.94)
        self.text_pad_x = round(34 * k)
        self.max_text_w = self.card_w - self.text_pad_x * 2
        self.wrapped_lines: list[tuple[str, str]] = [("header", LETTER_TO)]
        for idx, para in enumerate(LETTER_PARAGRAPHS):
            self.wrapped_lines.append(("gap", ""))
            for ln in self._wrap_text(self.body_font, para, self.max_text_w):
                kind = "accent" if idx == len(LETTER_PARAGRAPHS) - 1 else "body"
                self.wrapped_lines.append((kind, ln))
        self.total_chars = sum(len(text) for _, text in self.wrapped_lines) + len(LETTER_SIGN)

    @staticmethod
    def _wrap_text(font: pygame.font.Font, text: str, max_w: int) -> list[str]:
        words = text.split(" ")
        lines: list[str] = []
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            if font.size(cand)[0] <= max_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def badge_rect(self, t: float) -> pygame.Rect:
        bob = round(math.sin(t * 2.1) * 4.5 * self.k)
        bw, bh = self.badge_size
        return pygame.Rect(self.badge_x, self.badge_y + bob, bw, bh)

    @staticmethod
    def _draw_heart(surface: pygame.Surface, cx: float, cy: float, r: float, color: tuple[int, int, int]) -> None:
        pts = []
        for i in range(28):
            a = math.tau * i / 28.0
            x = 16.0 * (math.sin(a) ** 3)
            y = -(13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a))
            pts.append((cx + x * r / 17.0, cy + y * r / 17.0))
        pygame.draw.polygon(surface, color, pts)

    @staticmethod
    def _ease_in_out(x: float) -> float:
        x = max(0.0, min(1.0, x))
        return x * x * (3.0 - 2.0 * x)

    def draw_badge(self, surface: pygame.Surface, t: float, progress: float, hovered: bool) -> None:
        if progress > 0.35:
            return
        alpha_scale = max(0.0, 1.0 - progress / 0.35)
        rect = self.badge_rect(t)
        bw, bh = rect.size
        pad = round(14 * self.k)
        surf = pygame.Surface((bw + pad * 2, bh + pad * 2 + round(28 * self.k)), pygame.SRCALPHA)
        ox, oy = pad, pad

        # Soft pulsing halo behind the sealed envelope
        pulse = 0.5 + 0.5 * math.sin(t * 2.6)
        glow_alpha = int((42 + 48 * pulse + (36 if hovered else 0)) * alpha_scale)
        glow_rect = pygame.Rect(ox - 4, oy - 4, bw + 8, bh + 8)
        pygame.draw.rect(surf, (*SKY_AIR, glow_alpha), glow_rect, border_radius=max(4, round(8 * self.k)))

        # Envelope body
        body = pygame.Rect(ox, oy, bw, bh)
        fill_col = (*SKY_FROST, int(245 * alpha_scale))
        shade_col = (*SKY_ICE, int(245 * alpha_scale))
        border_col = (*SKY_DEEP, int(255 * alpha_scale))
        pygame.draw.rect(surf, fill_col, body, border_radius=max(3, round(5 * self.k)))
        # Side & bottom fold flaps
        cx, cy = ox + bw // 2, oy + int(bh * 0.56)
        pygame.draw.polygon(surf, shade_col, [(ox, oy + bh), (cx, cy), (ox + bw, oy + bh)])
        pygame.draw.line(surf, (*SKY_MID, int(180 * alpha_scale)), (ox, oy + bh), (cx, cy), 1)
        pygame.draw.line(surf, (*SKY_MID, int(180 * alpha_scale)), (ox + bw, oy + bh), (cx, cy), 1)
        # Top closed flap
        flap_tip = (cx, oy + int(bh * 0.58))
        pygame.draw.polygon(surf, fill_col, [(ox, oy), (ox + bw, oy), flap_tip])
        pygame.draw.line(surf, border_col, (ox, oy), flap_tip, max(1, round(1.5 * self.k)))
        pygame.draw.line(surf, border_col, (ox + bw, oy), flap_tip, max(1, round(1.5 * self.k)))
        pygame.draw.rect(surf, border_col, body, width=max(1, round(1.5 * self.k)),
                         border_radius=max(3, round(5 * self.k)))

        # Wax seal with crisp geometric heart
        seal_r = max(5, round(10 * self.k))
        seal_c = (cx, oy + int(bh * 0.56))
        pygame.draw.circle(surf, (*SKY_MID, int(255 * alpha_scale)), seal_c, seal_r)
        pygame.draw.circle(surf, (*SKY_DEEP, int(255 * alpha_scale)), seal_c, seal_r, 1)
        self._draw_heart(surf, seal_c[0], seal_c[1] + 0.5, seal_r * 0.62, SKY_FROST)

        # Crisp label beneath envelope
        lbl = self.label_font.render("for you [E]", True, SKY_FROST if hovered else SKY_ICE)
        lbl.set_alpha(int(230 * alpha_scale))
        surf.blit(lbl, (ox + (bw - lbl.get_width()) // 2, oy + bh + round(5 * self.k)))

        surface.blit(surf, (rect.x - pad, rect.y - pad))

    def draw_overlay(self, surface: pygame.Surface, t: float, progress: float, letter_t: float) -> None:
        if progress <= 0.001:
            return
        ease = self._ease_in_out(progress)
        # Soft deep-sky translucent veil (rich enough so open stationery reads cleanly)
        self.veil.fill((*SKY_VOID, int(232 * ease)))
        surface.blit(self.veil, (0, 0))

        # Centered envelope geometry (tucked low so the full letter reads effortlessly)
        env_w = self.env_w
        env_h = self.env_h
        env_x = (self.width - env_w) // 2
        pop_offset = round((1.0 - ease) * 42 * self.k)
        env_y = round(self.height * 0.695) + pop_offset
        cx = env_x + env_w // 2

        # Flap animation (0.0 -> 0.45): folds smoothly upward
        flap_p = self._ease_in_out(min(1.0, progress / 0.45))
        flap_h = env_h * 0.54
        tip_y = env_y + flap_h * math.cos(flap_p * math.pi)
        flap_open = flap_p >= 0.5

        # Card slide animation (0.20 -> 0.88)
        card_p = self._ease_in_out((progress - 0.20) / 0.68)
        card_w = self.card_w
        card_h = round(self.height * 0.655)
        card_x = cx - card_w // 2
        card_rest_y = env_y + round(env_h * 0.08)
        card_open_y = round(self.height * 0.06)
        card_y = round(card_rest_y + (card_open_y - card_rest_y) * card_p)

        # Back envelope interior
        pocket_rect = pygame.Rect(env_x, env_y, env_w, env_h)
        pygame.draw.rect(surface, SKY_MID, pocket_rect, border_radius=max(4, round(8 * self.k)))

        # When flap is folded open, draw it BEHIND the sliding letter card
        if flap_open:
            flap_pts = [(env_x, env_y), (env_x + env_w, env_y), (cx, tip_y)]
            pygame.draw.polygon(surface, SKY_AIR, flap_pts)
            pygame.draw.polygon(surface, SKY_DEEP, flap_pts, width=max(1, round(2 * self.k)))

        # Sliding letter card (clipped at envelope bottom so it never pokes through!)
        if card_p > 0.01:
            card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
            prev_clip = surface.get_clip()
            surface.set_clip(pygame.Rect(0, 0, self.width, env_y + env_h - 2))

            # Subtle drop shadow
            shadow = pygame.Surface((card_w + 16, card_h + 16), pygame.SRCALPHA)
            pygame.draw.rect(shadow, (0, 0, 0, int(90 * ease)), (8, 8, card_w, card_h),
                             border_radius=max(4, round(8 * self.k)))
            surface.blit(shadow, (card_x - 8, card_y - 4))
            # Paper surface
            pygame.draw.rect(surface, SKY_FROST, card_rect, border_radius=max(4, round(8 * self.k)))
            pygame.draw.rect(surface, SKY_MID, card_rect, width=max(1, round(2 * self.k)),
                             border_radius=max(4, round(8 * self.k)))
            # Delicate inner hairline frame
            inset = round(14 * self.k)
            inner = card_rect.inflate(-inset * 2, -inset * 2)
            pygame.draw.rect(surface, SKY_ICE, inner, width=1, border_radius=max(2, round(4 * self.k)))
            # Tiny top heart emblem on stationery
            self._draw_heart(surface, cx, card_y + round(28 * self.k), round(11 * self.k), SKY_AIR)

            # Typewriter reveal of the full heartfelt message
            chars_budget = max(0, int(letter_t * LETTER_TYPING_CPS))
            y_cursor = card_y + round(52 * self.k)
            pad_x = card_x + self.text_pad_x
            line_step = round(self.body_font.get_linesize() * 1.19)
            gap_step = round(self.body_font.get_linesize() * 0.54)
            header_step = round(self.to_font.get_linesize() * 1.24)

            for kind, line_text in self.wrapped_lines:
                if chars_budget <= 0:
                    break
                if kind == "gap":
                    y_cursor += gap_step
                    continue
                shown = line_text[:chars_budget]
                chars_budget -= len(line_text)
                if kind == "header":
                    surf_t = self.to_font.render(shown, True, SKY_VOID)
                    surface.blit(surf_t, (cx - surf_t.get_width() // 2, y_cursor))
                    y_cursor += header_step
                elif kind == "accent":
                    surf_t = self.body_font.render(shown, True, SKY_DEEP)
                    surface.blit(surf_t, (pad_x, y_cursor))
                    y_cursor += line_step
                else:
                    surf_t = self.body_font.render(shown, True, SKY_OCEAN)
                    surface.blit(surf_t, (pad_x, y_cursor))
                    y_cursor += line_step

            # Signature clearly positioned right beneath the closing line, above the envelope fold
            if chars_budget > 0:
                shown_sign = LETTER_SIGN[:chars_budget]
                sign_surf = self.sign_font.render(shown_sign, True, SKY_DEEP)
                sign_x = card_x + card_w - self.text_pad_x - sign_surf.get_width()
                sign_y = min(y_cursor + round(10 * self.k), env_y - round(38 * self.k))
                surface.blit(sign_surf, (sign_x, sign_y))

            surface.set_clip(prev_clip)

        # Front envelope pocket (lower fold hides the tucked bottom of the letter)
        pocket_mid_y = env_y + round(env_h * 0.44)
        # Left & right side flaps
        pygame.draw.polygon(surface, SKY_ICE, [(env_x, env_y), (cx, pocket_mid_y), (env_x, env_y + env_h)])
        pygame.draw.polygon(surface, SKY_ICE, [(env_x + env_w, env_y), (cx, pocket_mid_y), (env_x + env_w, env_y + env_h)])
        # Bottom V flap
        pygame.draw.polygon(surface, SKY_FROST, [(env_x, env_y + env_h), (cx, pocket_mid_y - round(6 * self.k)),
                                                 (env_x + env_w, env_y + env_h)])
        pygame.draw.line(surface, SKY_MID, (env_x, env_y + env_h), (cx, pocket_mid_y - round(6 * self.k)), 1)
        pygame.draw.line(surface, SKY_MID, (env_x + env_w, env_y + env_h), (cx, pocket_mid_y - round(6 * self.k)), 1)
        pygame.draw.rect(surface, SKY_DEEP, pocket_rect, width=max(1, round(2 * self.k)),
                         border_radius=max(4, round(8 * self.k)))

        # When flap is still closed/mid-flip, draw it IN FRONT of the pocket
        if not flap_open:
            flap_pts = [(env_x, env_y), (env_x + env_w, env_y), (cx, tip_y)]
            pygame.draw.polygon(surface, SKY_FROST, flap_pts)
            pygame.draw.polygon(surface, SKY_DEEP, flap_pts, width=max(1, round(2 * self.k)))

        # Wax seal fades away smoothly as flap breaks open
        if flap_p < 0.35:
            seal_alpha = int(255 * (1.0 - flap_p / 0.35))
            seal_r = max(14, round(24 * self.k))
            seal_surf = pygame.Surface((seal_r * 2 + 4, seal_r * 2 + 4), pygame.SRCALPHA)
            sc = seal_r + 2
            pygame.draw.circle(seal_surf, (*SKY_MID, seal_alpha), (sc, sc), seal_r)
            pygame.draw.circle(seal_surf, (*SKY_DEEP, seal_alpha), (sc, sc), seal_r, 2)
            self._draw_heart(seal_surf, sc, sc + 1, seal_r * 0.62, (*SKY_FROST, seal_alpha))
            surface.blit(seal_surf, (cx - sc, round(tip_y) - sc))

        # Subtle dismiss / skip-typing hint below the envelope
        if progress > 0.55:
            hint_alpha = int(205 * min(1.0, (progress - 0.55) / 0.35))
            typing_done = letter_t * LETTER_TYPING_CPS >= self.total_chars
            hint_msg = (
                "click anywhere or press E / Esc to fold back"
                if typing_done
                else "click to reveal full letter · E / Esc to close"
            )
            hint = self.hint_font.render(hint_msg, True, SKY_ICE)
            hint.set_alpha(hint_alpha)
            surface.blit(hint, ((self.width - hint.get_width()) // 2, env_y + env_h + round(22 * self.k)))


class NewYearPainter:
    def __init__(self, width: int, height: int):
        self.k = width / lb.WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(lb.CHAR_SIZE * self.k))
        font = lb.load_font(size, lb.BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * lb.LINE_HEIGHT))
        self.hud_font = lb.load_font(max(12, round(lb.HUD_SIZE * self.k)))
        self.hint_font = lb.load_font(max(10, round(lb.HUD_SIZE * self.k * 0.68)))
        self.title_font = lb.load_font(max(18, round(46 * self.k)), bold=True)
        self.sub_font = lb.load_font(max(11, round(24 * self.k)), bold=False)

        self.scene = NewYearScene(width, height, self.cell_w, self.cell_h)
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)
        self._rows, self._cols = np.indices((self.scene.rows, self.scene.cols))
        self._luma = np.array([0.30, 0.59, 0.11])
        vertical = 1.0 - self._rows / max(1, self.scene.rows - 1)
        scatter = lb.spread_order(self.scene.rows, self.scene.cols)
        self._reveal_threshold = np.clip(0.68 * vertical + 0.32 * scatter, 0.0, 1.0)

        self.motes = live.FloatingMotes(width, height, font)
        self.petals = FallingPetals(width, height, font)
        self.fireflies = Fireflies(width, height, font)
        self.fireworks = Fireworks(width, height, lb.load_font(max(10, round(size * 1.15)), lb.BOLD))
        self.envelope = EnvelopeLetter(width, height, self.k)
        # Subtle luxury midnight gradient (#000521 -> #020C47 -> #011F65)
        self.bg_surface = pygame.Surface(self.size, 0, 32)
        arr = np.zeros((width, height, 3), dtype=np.uint8)
        t = np.linspace(0.0, 1.0, height, dtype=np.float32)
        # Smooth blend from #000521 (top) -> #020C47 (mid) -> #011F65 (bottom glow)
        c0 = np.array(SKY_VOID, dtype=np.float32)
        c1 = np.array(SKY_OCEAN, dtype=np.float32)
        c2 = np.array(SKY_DEEP, dtype=np.float32)
        grad = np.where(
            t[:, None] < 0.62,
            c0 + (c1 - c0) * (t[:, None] / 0.62),
            c1 + (c2 - c1) * ((t[:, None] - 0.62) / 0.38),
        )
        arr[:] = np.clip(grad[None, :, :], 0, 255).astype(np.uint8)
        pygame.surfarray.blit_array(self.bg_surface, arr)

    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(t for group in lb.TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            gray = np.rint(255 * (lb.CELL_FILL + (1 - lb.CELL_FILL) * ink)).astype(np.uint32)
            self.atlas[i] = gray * 0x010101
        flat = [t for group in lb.TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    def draw_frame(
        self,
        t: float,
        intro_t: float,
        yaw_deg: float,
        tilt_deg: float,
        view_width: float,
        bloom: np.ndarray,
        reveal: float,
        b1: tuple[float, np.ndarray, np.ndarray],
        b2: tuple[float, np.ndarray, np.ndarray],
        key_light: np.ndarray,
        theme_idx: int,
        fireworks_on: bool,
        fps: float,
        paused: bool,
        env_progress: float = 0.0,
        letter_t: float = 0.0,
        env_hovered: bool = False,
        music_status: str = "",
    ) -> pygame.Surface:
        theme_name, mat, bias, accent, title_col = THEMES[theme_idx]
        color, material = self.scene.render_newyear(
            yaw_deg, tilt_deg, view_width, bloom, b1, b2, key_light, t
        )
        if theme_idx != 0:
            color = np.clip(color @ mat.T + bias, 0, 255)

        light = color @ self._luma
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        char = self.tokens[token, (self._cols + 5 * self._rows) % self.token_len[token]]
        char[light < 6] = self.blank

        if reveal < 1.0:
            hidden = self._reveal_threshold > reveal
            char[hidden] = self.blank
            color[hidden] = SKY_VOID

        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

        self.canvas.blit(self.bg_surface, (0, 0))
        self.fireworks.update_and_draw(self.canvas, t, fireworks_on)
        self.motes.draw(self.canvas, t)
        self.petals.draw(self.canvas, t)
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self.fireflies.draw(self.canvas, t)
        self._draw_greeting(intro_t, t, title_col, accent)
        if env_progress < 0.25:
            self._draw_hud(int((char != self.blank).sum()), yaw_deg, float(bloom.mean()), theme_name, fps, paused, music_status)
        self.envelope.draw_badge(self.canvas, t, env_progress, env_hovered)
        self.envelope.draw_overlay(self.canvas, t, env_progress, letter_t)
        return self.canvas

    def _draw_greeting(
        self, intro_t: float, t: float, title_col: tuple[int, int, int], accent: tuple[int, int, int]
    ) -> None:
        # Typewriter reveal starting smoothly at t=0.4s
        top_y = round(self.size[1] * 0.065)
        n_title = max(0, min(len(YEAR_TEXT), int((intro_t - 0.35) * 14.0)))
        n_sub = max(0, min(len(SUB_TEXT), int((intro_t - 2.0) * 20.0)))

        shown_title = YEAR_TEXT[:n_title]
        if n_title < len(YEAR_TEXT) and int(t * 3.0) % 2 == 0:
            shown_title += "_"

        if shown_title:
            # Gentle warm shimmer breathing on the title
            pulse = 0.88 + 0.12 * math.sin(t * 2.2)
            col = tuple(min(255, int(c * pulse)) for c in title_col)
            glow_surf = self.title_font.render(shown_title, True, accent)
            glow_surf.set_alpha(55)
            text_surf = self.title_font.render(shown_title, True, col)
            cx = (self.size[0] - text_surf.get_width()) // 2
            self.canvas.blit(glow_surf, (cx - 1, top_y + 1))
            self.canvas.blit(glow_surf, (cx + 1, top_y - 1))
            self.canvas.blit(text_surf, (cx, top_y))

        if n_sub > 0:
            shown_sub = SUB_TEXT[:n_sub]
            sub_y = top_y + self.title_font.get_linesize() + round(8 * self.k)
            sub_surf = self.sub_font.render(shown_sub, True, (224, 214, 222))
            sub_x = (self.size[0] - sub_surf.get_width()) // 2
            self.canvas.blit(sub_surf, (sub_x, sub_y))

    def _draw_hud(
        self,
        letters: int,
        yaw_deg: float,
        bloom: float,
        theme_name: str,
        fps: float,
        paused: bool,
        music_status: str = "",
    ) -> None:
        font, margin = self.hud_font, round(lb.HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.22)
        state = "paused" if paused else f"{fps:4.1f} fps"
        lines = (
            ("yrachie", lb.HUD_COLOR),
            ("Happy New Year Muy Dearest Dhaine", lb.HUD_DIM),
            (f"rotation {yaw_deg % 360:06.2f}°   bloom {bloom:4.0%}", lb.HUD_DIM),
            (f"letters {letters:,}   {state}", lb.HUD_DIM),
        )
        hint_lines = (
            "drag: orbit · wheel: zoom · space: pause · R: replay",
            "E: letter · M: music · T: theme · F: fireworks · Esc",
        )
        hint_step = round(self.hint_font.get_linesize() * 1.15)
        hint_h = hint_step * len(hint_lines) + round(6 * self.k)
        top = self.size[1] - margin - line * len(lines) - hint_h
        if music_status:
            ms_surf = self.hint_font.render(music_status, True, SKY_ICE)
            self.canvas.blit(ms_surf, (margin, top - round(ms_surf.get_height() * 1.45)))
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))
        hint_top = top + line * len(lines) + round(6 * self.k)
        for i, s in enumerate(hint_lines):
            self.canvas.blit(self.hint_font.render(s, True, (105, 105, 105)), (margin, hint_top + i * hint_step))


class MusicPlayer:
    """Loads and controls the envelope soundtrack with graceful fallbacks."""

    def __init__(self, path: Path):
        self.path = path
        self.ready = False
        self.started = False
        self.muted = False
        if not path.exists():
            print(f"Music file not found: {path}")
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.set_volume(MUSIC_VOLUME)
            self.ready = True
            print(f"Music ready: {path.name} ({MUSIC_TITLE})")
        except pygame.error as exc:
            print(f"Audio unavailable: {exc}")

    def start_for_envelope(self) -> None:
        if not self.ready:
            return
        try:
            if not self.started or not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(loops=-1, fade_ms=1200)
                self.started = True
                self.muted = False
                pygame.mixer.music.set_volume(MUSIC_VOLUME)
                print(f"Playing: {MUSIC_TITLE}")
            elif self.muted:
                pygame.mixer.music.unpause()
                self.muted = False
        except pygame.error as exc:
            print(f"Could not play music: {exc}")

    def toggle_mute(self) -> None:
        if not self.ready:
            return
        if not self.started:
            self.start_for_envelope()
            return
        try:
            if self.muted:
                pygame.mixer.music.unpause()
                self.muted = False
            else:
                pygame.mixer.music.pause()
                self.muted = True
        except pygame.error as exc:
            print(f"Could not toggle music: {exc}")

    def status_text(self) -> str:
        if not self.ready or not self.started:
            return ""
        if self.muted:
            return f"♪ muted · {MUSIC_TITLE} [M]"
        return f"♪ {MUSIC_TITLE}"

    def stop(self) -> None:
        if self.ready:
            try:
                pygame.mixer.music.stop()
            except pygame.error:
                pass


def main() -> None:
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    painter: NewYearPainter | None = None
    music: MusicPlayer | None = None
    try:
        music = MusicPlayer(Path(__file__).with_name(MUSIC_FILE))
        pygame.display.set_mode((1, 1), pygame.HIDDEN)
        width, height = live.pick_window_size()
        print(f"Building Happy New Year live bouquet ({width}x{height})...")
        painter = NewYearPainter(width, height)
        base_bloom = painter.scene.base_bloom

        pygame.display.set_caption("Happy New Year Muy Dearest Dhaine — E: letter & music · M: mute · T: theme · Esc: quit")
        window = pygame.display.set_mode((width, height))
        clock = pygame.time.Clock()

        yaw = lb.TURN
        tilt = lb.CAMERA_TILT
        view_width = lb.VIEW_WIDTH
        spin_speed = SPIN_SPEED
        theme_idx = 0
        fireworks_on = True
        paused = False
        dragging = False
        last_mouse = (0, 0)
        mouse_pos = (0, 0)
        cursor_nx, cursor_ny = -0.35, -0.35
        env_open = False
        env_progress = 0.0
        letter_t = 0.0
        sim_t = 0.0
        intro_t = 0.0
        fps_smooth = float(TARGET_FPS)
        running = True

        # Trigger one welcoming firework burst right after startup
        painter.fireworks.spawn(0.6, x_frac=0.28, y_frac=0.22)
        painter.fireworks.spawn(0.95, x_frac=0.74, y_frac=0.18)

        while running:
            dt = min(clock.tick(TARGET_FPS) / 1000.0, 0.1)
            if dt > 1e-4:
                fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15

            badge_rect = painter.envelope.badge_rect(sim_t)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if env_open:
                            env_open = False
                        else:
                            running = False
                    elif event.key == pygame.K_e:
                        env_open = not env_open
                        if env_open:
                            letter_t = 0.0
                            music.start_for_envelope()
                    elif event.key == pygame.K_m:
                        music.toggle_mute()
                    elif event.key == pygame.K_SPACE and not env_open:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        intro_t = 0.0
                        paused = False
                        env_open = False
                        painter.fireworks.spawn(sim_t + 0.1, x_frac=0.26, y_frac=0.22)
                        painter.fireworks.spawn(sim_t + 0.45, x_frac=0.76, y_frac=0.19)
                    elif event.key == pygame.K_t:
                        theme_idx = (theme_idx + 1) % len(THEMES)
                    elif event.key == pygame.K_f:
                        fireworks_on = not fireworks_on
                    elif event.key == pygame.K_LEFT:
                        spin_speed = max(-60.0, spin_speed - 6.0)
                    elif event.key == pygame.K_RIGHT:
                        spin_speed = min(60.0, spin_speed + 6.0)
                    elif event.key == pygame.K_s:
                        snap = Path(__file__).with_name("lily_bouquet_newyear_snapshot.png")
                        pygame.image.save(painter.canvas, str(snap))
                        print(f"Saved snapshot: {snap}")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if env_open:
                        if letter_t * LETTER_TYPING_CPS < painter.envelope.total_chars:
                            letter_t = painter.envelope.total_chars / LETTER_TYPING_CPS + 1.0
                        else:
                            env_open = False
                    elif badge_rect.inflate(14, 24).collidepoint(event.pos):
                        env_open = True
                        letter_t = 0.0
                        music.start_for_envelope()
                    else:
                        dragging = True
                        last_mouse = event.pos
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif event.type == pygame.MOUSEMOTION:
                    mouse_pos = event.pos
                    cursor_nx = (event.pos[0] / width) * 2.0 - 1.0
                    cursor_ny = (event.pos[1] / height) * 2.0 - 1.0
                    if dragging and not env_open:
                        dx = event.pos[0] - last_mouse[0]
                        dy = event.pos[1] - last_mouse[1]
                        last_mouse = event.pos
                        yaw += dx * 0.45
                        tilt = max(-10.0, min(70.0, tilt + dy * 0.35))
                elif event.type == pygame.MOUSEWHEEL and not env_open:
                    view_width = max(4.8, min(9.2, view_width - event.y * 0.35))

            if not paused:
                sim_t += dt
                intro_t += dt
                if not dragging and not env_open:
                    yaw += spin_speed * dt

            # Smooth envelope open/close & letter typewriter animation
            target_p = 1.0 if env_open else 0.0
            speed = 1.15 if env_open else 1.55
            if env_progress < target_p:
                env_progress = min(target_p, env_progress + dt * speed)
            elif env_progress > target_p:
                env_progress = max(target_p, env_progress - dt * speed)
            if env_open and env_progress > 0.50:
                letter_t += dt
            elif not env_open and env_progress <= 0.05:
                letter_t = 0.0

            env_hovered = (not env_open) and badge_rect.inflate(14, 24).collidepoint(mouse_pos)

            # Gentle wind sway layered smoothly on top of camera pose
            sway_yaw = yaw + (0.0 if dragging else 1.8 * math.sin(sim_t * 0.55))
            sway_tilt = tilt + (0.0 if dragging else 1.5 * math.sin(sim_t * 0.85))

            # Cursor-guided key spotlight
            key_light = lb.normalize(np.array([
                cursor_nx * 0.75 - 0.15,
                -cursor_ny * 0.55 + 0.52,
                0.70,
            ], dtype=np.float64))

            reveal = live.ease_out_cubic(intro_t / live.REVEAL_DURATION)
            bloom = live.compute_bloom(intro_t, sim_t, base_bloom)
            b1 = live.butterfly_motion(sim_t)
            b2 = butterfly2_motion(sim_t)

            frame = painter.draw_frame(
                sim_t, intro_t, sway_yaw, sway_tilt, view_width, bloom, reveal,
                b1, b2, key_light, theme_idx, fireworks_on, fps_smooth, paused,
                env_progress=env_progress, letter_t=letter_t, env_hovered=env_hovered,
                music_status=music.status_text(),
            )
            window.blit(frame, (0, 0))
            pygame.display.flip()
    finally:
        if music is not None:
            music.stop()
        if painter is not None:
            painter.scene.pool.shutdown(wait=False)
        pygame.quit()


if __name__ == "__main__":
    main()
