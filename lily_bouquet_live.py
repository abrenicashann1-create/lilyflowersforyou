from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import pygame

import lily_bouquet as lb


TARGET_FPS = 30
SPIN_SPEED = 14.0  # degrees per second
REVEAL_DURATION = 2.0  # seconds for letter-by-letter materialize
BLOOM_DURATION = 4.2  # seconds for staggered lily bloom
MOTE_COUNT = 38


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def butterfly_motion(t: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute wing angle (deg), position, and heading for time t (seconds)."""
    # Gentle hovering figure-8 orbit around the bouquet's original butterfly spot
    base = np.array(lb.BUTTERFLY_AT, dtype=np.float64)
    orbit_t = t * 0.48
    offset = np.array([
        0.58 * math.sin(orbit_t),
        0.26 * math.sin(orbit_t * 1.7 + 0.4) + 0.14 * math.sin(t * 2.4),
        0.46 * math.sin(orbit_t * 2.0),
    ])
    pos = base + offset

    # Approximate velocity vector for natural heading
    vel = np.array([
        0.58 * 0.48 * math.cos(orbit_t),
        0.26 * 0.48 * 1.7 * math.cos(orbit_t * 1.7 + 0.4),
        0.46 * 0.48 * 2.0 * math.cos(orbit_t * 2.0),
    ])
    base_heading = np.array(lb.BUTTERFLY_HEADING, dtype=np.float64)
    heading = lb.normalize(base_heading * 0.55 + lb.normalize(vel) * 0.45)

    # Organic flapping: bursts of quick wingbeats with brief glides
    burst = 0.55 + 0.45 * math.sin(t * 0.9)
    flap = math.sin(t * 11.5) * (34.0 * burst + 10.0)
    wings_deg = -6.0 + flap
    return wings_deg, heading, pos


class LiveScene(lb.Scene):
    """Animated wrapper over lily_bouquet.Scene without mutating module globals."""

    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        super().__init__(width, height, cell_w, cell_h)
        self.width = width
        self.height = height
        self.base_bloom = self.lilies.bloom.astype(np.float64).copy()
        self._luma = np.array([0.30, 0.59, 0.11], dtype=np.float32)

    def _butterfly_pose(
        self, wings_deg: float, heading: np.ndarray, at: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        wings = math.radians(wings_deg)
        c, s = math.cos(wings), math.sin(wings)
        x, z = self.butterfly.wing.T
        right = np.stack([x * c, x * s, z], axis=1)
        pos = np.concatenate([right, right * (-1, 1, 1), self.butterfly.body])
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

    def render_frame(
        self,
        yaw_deg: float,
        tilt_deg: float,
        view_width: float,
        bloom: np.ndarray,
        wings_deg: float,
        fly_heading: np.ndarray,
        fly_at: np.ndarray,
        twinkle_t: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.focal = self.width * lb.CAMERA_DISTANCE / view_width
        self.lilies.bloom = bloom

        yaw = math.radians(yaw_deg)
        tilt = math.radians(tilt_deg)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        view = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        turn = (view @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)
        curves = self.lilies.curves()

        ids = self._select(turn)
        fly_pos = fly_nrm = None
        if self.butterfly:
            fly_pos, fly_nrm = (a @ view.T for a in self._butterfly_pose(wings_deg, fly_heading, fly_at))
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

        # Delicate twinkling shimmer on dew drops
        dew_mask = material.reshape(shape) == lb.DEW_M
        if np.any(dew_mask):
            rr, cc = np.nonzero(dew_mask)
            pulse = 0.5 + 0.5 * np.sin(twinkle_t * 3.8 + rr * 1.7 + cc * 2.9)
            extra = np.where(pulse > 0.86, (pulse - 0.86) / 0.14 * 0.65, 0.0)
            sparkle_grid = sparkle.reshape(shape).copy()
            sparkle_grid[rr, cc] = np.maximum(sparkle_grid[rr, cc], extra)
        else:
            sparkle_grid = sparkle.reshape(shape)

        color = lb.mix(color, lb.rgb((255, 255, 255)), np.minimum(sparkle_grid, 1.0))
        material = material.reshape(shape)
        self._close_gaps(near.reshape(shape), color, material)
        return np.clip(color, 0, 255), material


class FloatingMotes:
    """Subtle drifting sparkle characters floating around the bouquet."""

    GLYPHS = ("·", ".", "*", "+", "°", "~")
    COLORS = (
        (255, 198, 224),
        (255, 232, 240),
        (165, 222, 255),
        (255, 228, 178),
    )

    def __init__(self, width: int, height: int, font: pygame.font.Font, count: int = MOTE_COUNT):
        self.width = width
        self.height = height
        rng = np.random.default_rng(7)
        self.x = rng.uniform(0.03, 0.97, count) * width
        self.y = rng.uniform(0.0, 1.0, count) * height
        self.speed_y = rng.uniform(10.0, 28.0, count)
        self.sway_amp = rng.uniform(8.0, 22.0, count)
        self.sway_freq = rng.uniform(0.45, 1.1, count)
        self.phase = rng.uniform(0.0, math.tau, count)
        self.twinkle_freq = rng.uniform(1.2, 2.8, count)
        self.glyphs = [font.render(self.GLYPHS[i % len(self.GLYPHS)], True, self.COLORS[i % len(self.COLORS)])
                       for i in range(count)]

    def draw(self, surface: pygame.Surface, t: float) -> None:
        for i, glyph in enumerate(self.glyphs):
            y = (self.y[i] - t * self.speed_y[i]) % self.height
            x = self.x[i] + math.sin(t * self.sway_freq[i] + self.phase[i]) * self.sway_amp[i]
            alpha = int(145 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * self.twinkle_freq[i] + self.phase[i]))))
            glyph.set_alpha(alpha)
            surface.blit(glyph, (int(x), int(y)))


class LivePainter:
    def __init__(self, width: int, height: int):
        self.k = width / lb.WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(lb.CHAR_SIZE * self.k))
        font = lb.load_font(size, lb.BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * lb.LINE_HEIGHT))
        self.hud_font = lb.load_font(max(12, round(lb.HUD_SIZE * self.k)))
        self.hint_font = lb.load_font(max(10, round(lb.HUD_SIZE * self.k * 0.72)))
        self.scene = LiveScene(width, height, self.cell_w, self.cell_h)
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)
        self._rows, self._cols = np.indices((self.scene.rows, self.scene.cols))
        self._luma = np.array([0.30, 0.59, 0.11])
        # Smooth organic reveal order (bottom-up + soft pseudo-random scatter)
        vertical = 1.0 - self._rows / max(1, self.scene.rows - 1)
        scatter = lb.spread_order(self.scene.rows, self.scene.cols)
        self._reveal_threshold = np.clip(0.68 * vertical + 0.32 * scatter, 0.0, 1.0)
        self.motes = FloatingMotes(width, height, font)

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
        yaw_deg: float,
        tilt_deg: float,
        view_width: float,
        bloom: np.ndarray,
        reveal: float,
        wings_deg: float,
        fly_heading: np.ndarray,
        fly_at: np.ndarray,
        fps: float,
        paused: bool,
    ) -> pygame.Surface:
        color, material = self.scene.render_frame(
            yaw_deg, tilt_deg, view_width, bloom, wings_deg, fly_heading, fly_at, t
        )
        light = color @ self._luma
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        char = self.tokens[token, (self._cols + 5 * self._rows) % self.token_len[token]]
        char[light < 6] = self.blank

        if reveal < 1.0:
            hidden = self._reveal_threshold > reveal
            char[hidden] = self.blank
            color[hidden] = lb.BACKGROUND

        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

        self.canvas.fill(lb.BACKGROUND)
        self.motes.draw(self.canvas, t)
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_hud(int((char != self.blank).sum()), yaw_deg, float(bloom.mean()), fps, paused)
        return self.canvas

    def _draw_hud(self, letters: int, yaw_deg: float, bloom: float, fps: float, paused: bool) -> None:
        font, margin = self.hud_font, round(lb.HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        state = "paused" if paused else f"{fps:4.1f} fps"
        lines = (
            (lb.USERNAME, lb.HUD_COLOR),
            (f"rotation {yaw_deg % 360:06.2f}°   bloom {bloom:4.0%}", lb.HUD_DIM),
            (f"letters {letters:,}   {state}", lb.HUD_DIM),
        )
        hint_lines = (
            "drag: orbit  ·  wheel: zoom  ·  space: pause",
            "R: replay bloom  ·  S: save PNG  ·  Esc: quit",
        )
        hint_step = round(self.hint_font.get_linesize() * 1.15)
        hint_h = hint_step * len(hint_lines) + round(6 * self.k)
        top = self.size[1] - margin - line * len(lines) - hint_h
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))
        hint_top = top + line * len(lines) + round(6 * self.k)
        for i, s in enumerate(hint_lines):
            self.canvas.blit(self.hint_font.render(s, True, (105, 105, 105)), (margin, hint_top + i * hint_step))


def compute_bloom(intro_t: float, t: float, base_bloom: np.ndarray) -> np.ndarray:
    """Staggered unfolding from buds (0.08) to target bloom, plus gentle breathing."""
    n = len(base_bloom)
    offsets = np.arange(n) * 0.16
    span = max(0.5, BLOOM_DURATION - offsets[-1])
    bloom = np.empty(n, dtype=np.float64)
    for i in range(n):
        p = ease_out_cubic((intro_t - offsets[i]) / span)
        breath = 0.022 * math.sin(t * 1.15 + i * 0.9) * p
        val = 0.08 + (base_bloom[i] - 0.08) * p + breath
        bloom[i] = max(0.05, min(1.0, val))
    return bloom


def pick_window_size() -> tuple[int, int]:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.92 / lb.WIDTH, desk_h * 0.88 / lb.HEIGHT)
    w = min(600, max(360, round(lb.WIDTH * fit)))
    h = round(w * lb.HEIGHT / lb.WIDTH)
    return w, h


def main() -> None:
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    painter: LivePainter | None = None
    try:
        pygame.display.set_mode((1, 1), pygame.HIDDEN)
        width, height = pick_window_size()
        print(f"Building live bouquet ({width}x{height})...")
        painter = LivePainter(width, height)
        base_bloom = painter.scene.base_bloom

        pygame.display.set_caption("lily_bouquet_live — drag to orbit, Space pause, R replay, S save, Esc quit")
        window = pygame.display.set_mode((width, height))
        clock = pygame.time.Clock()

        yaw = lb.TURN
        tilt = lb.CAMERA_TILT
        view_width = lb.VIEW_WIDTH
        spin_speed = SPIN_SPEED
        paused = False
        dragging = False
        last_mouse = (0, 0)
        sim_t = 0.0
        intro_t = 0.0
        fps_smooth = float(TARGET_FPS)
        running = True

        while running:
            dt = min(clock.tick(TARGET_FPS) / 1000.0, 0.1)
            if dt > 1e-4:
                fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        intro_t = 0.0
                        paused = False
                    elif event.key == pygame.K_LEFT:
                        spin_speed = max(-60.0, spin_speed - 6.0)
                    elif event.key == pygame.K_RIGHT:
                        spin_speed = min(60.0, spin_speed + 6.0)
                    elif event.key == pygame.K_s:
                        snap = Path(__file__).with_name("lily_bouquet_snapshot.png")
                        pygame.image.save(painter.canvas, str(snap))
                        print(f"Saved snapshot: {snap}")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif event.type == pygame.MOUSEMOTION and dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    last_mouse = event.pos
                    yaw += dx * 0.45
                    tilt = max(-10.0, min(70.0, tilt + dy * 0.35))
                elif event.type == pygame.MOUSEWHEEL:
                    view_width = max(4.8, min(9.2, view_width - event.y * 0.35))

            if not paused:
                sim_t += dt
                intro_t += dt
                if not dragging:
                    yaw += spin_speed * dt

            reveal = ease_out_cubic(intro_t / REVEAL_DURATION)
            bloom = compute_bloom(intro_t, sim_t, base_bloom)
            wings_deg, fly_heading, fly_at = butterfly_motion(sim_t)

            frame = painter.draw_frame(
                sim_t, yaw, tilt, view_width, bloom, reveal, wings_deg, fly_heading, fly_at, fps_smooth, paused
            )
            window.blit(frame, (0, 0))
            pygame.display.flip()
    finally:
        if painter is not None:
            painter.scene.pool.shutdown(wait=False)
        pygame.quit()


if __name__ == "__main__":
    main()
