"""foveated-view: a paragraph seen through a fovea; blur grows linearly with distance from the gaze."""
from manim import *
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

config.background_color = "#0f1117"

W, H = 740, 400
BG = np.array([15, 17, 23], dtype=np.float32)
FG = np.array([226, 230, 236], dtype=np.float32)
TEXT = [
    "A foveated observer sees only a small region",
    "in full detail. Everything else is blurred, yet",
    "still clear enough to suggest where the next",
    "look should go. Moving the gaze moves the sharp",
    "region, so a whole page can be read one fixation",
    "at a time, at a fraction of the cost of seeing",
    "every part of it at once.",
]
GAZES = [(150, 40), (430, 148), (600, 256), (230, 364)]   # centres of words on lines 1, 3, 5 and 7
SIGMA_PER_PX = 0.045                                        # sigma(r) = 0.045 r: the linear acuity law
LEVELS = [0, 1, 2, 4, 8, 16]


def render_text() -> np.ndarray:
    """Grayscale ink mask in [0, 1] of the paragraph."""
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("C:/Windows/Fonts/georgia.ttf", 32)
    for i, line in enumerate(TEXT):
        draw.text((24, 22 + i * 54), line, fill=255, font=font)
    return np.asarray(img, dtype=np.float32) / 255.0


def foveate(ink: np.ndarray, gaze: tuple[int, int]) -> np.ndarray:
    """Blend a stack of uniformly blurred copies so each pixel gets sigma = 0.045 * distance to gaze."""
    stack = np.stack([ink if s == 0 else gaussian_filter(ink, s) for s in LEVELS])
    yy, xx = np.mgrid[:H, :W]
    sigma = np.clip(SIGMA_PER_PX * np.hypot(xx - gaze[0], yy - gaze[1]), 0, LEVELS[-1])
    idx = np.clip(np.searchsorted(LEVELS, sigma) - 1, 0, len(LEVELS) - 2)
    lo, hi = np.take(LEVELS, idx), np.take(LEVELS, idx + 1)
    t = ((sigma - lo) / (hi - lo))[None]
    a = np.take_along_axis(stack, idx[None], 0)
    b = np.take_along_axis(stack, (idx + 1)[None], 0)
    out = ((1 - t) * a + t * b)[0]
    rgb = BG + out[..., None] * (FG - BG)
    return rgb.clip(0, 255).astype(np.uint8)


class FoveatedView(Scene):
    def construct(self):
        ink = render_text()
        height = 5.0
        scale = height / H
        centre = np.array([0.0, 0.35, 0.0])

        def to_scene(p):
            return centre + np.array([(p[0] - W / 2) * scale, -(p[1] - H / 2) * scale, 0.0])

        frames = []
        for g in GAZES:
            im = ImageMobject(foveate(ink, g))
            im.height = height
            im.move_to(centre)
            frames.append(im)

        ring = Circle(radius=42 * scale, color=ORANGE, stroke_width=5).move_to(to_scene(GAZES[0]))
        ring.set_z_index(10)                                  # keep the ring above the crossfading images
        caption = Text("detail falls off linearly with distance from the gaze", font_size=26, color=GREY_B)
        caption.next_to(frames[0], DOWN, buff=0.45)

        self.add(frames[0], ring, caption)
        current = frames[0]
        for k in [1, 2, 3, 0]:
            self.wait(1.9)
            nxt = frames[k]
            self.play(FadeIn(nxt), FadeOut(current), ring.animate.move_to(to_scene(GAZES[k])),
                      run_time=0.6, rate_func=smooth)
            current = nxt
