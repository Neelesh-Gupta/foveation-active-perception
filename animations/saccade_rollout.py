"""saccade-rollout: coarse glance -> one saccade -> sharp foveal crop, on real rollouts saved by cell 10."""
from pathlib import Path

from manim import *
import numpy as np

config.background_color = "#0f1117"

DATA = np.load(Path(__file__).resolve().parent / "saccade_rollout_data.npz")
EXAMPLES = [1, 3, 2]          # two correct reads and one misread (a 9 read as 1); 8 of the 12 saved rollouts are correct
SIDE = 3.8                    # on-screen side of each panel
PX = SIDE / 128
FOVEA = 32
Y0 = 0.6
CENTRES = [np.array([-4.75, Y0, 0]), np.array([0.0, Y0, 0]), np.array([4.75, Y0, 0])]


def gray_image(a: np.ndarray, side: float) -> ImageMobject:
    rgb = np.repeat((np.clip(a, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
    img = ImageMobject(rgb)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.height = side
    return img


def canvas_point(x: float, y: float) -> np.ndarray:
    """Canvas pixel (x right, y down) -> scene point inside the middle panel."""
    return CENTRES[1] + np.array([(x - 64) * PX, -(y - 64) * PX, 0.0])


class SaccadeRollout(Scene):
    def construct(self):
        frames = VGroup(*[Square(side_length=SIDE, stroke_color=GREY_D, stroke_width=1.5).move_to(c) for c in CENTRES])
        titles = VGroup(
            Text("A: uniform low-res\n64 tokens", font_size=24, line_spacing=0.8),
            Text("C step 1: coarse glance\n16 tokens", font_size=24, line_spacing=0.8),
            Text("C step 2: fovea crop\n16 tokens", font_size=24, line_spacing=0.8),
        )
        for t, f in zip(titles, frames):
            t.next_to(f, UP, buff=0.15)
        sub_a = Text("digit is 2 px wide", font_size=20, color=GREY_B).next_to(frames[0], DOWN, buff=0.12)

        # cost bars, C relative to B
        bar_w, x_left = 5.2, -1.6
        def bar(frac, y, label, colour):
            back = Rectangle(width=bar_w, height=0.26, stroke_width=0, fill_color=GREY_D, fill_opacity=1)
            back.move_to([x_left + bar_w / 2, y, 0])
            front = Rectangle(width=max(bar_w * frac, 0.03), height=0.26, stroke_width=0, fill_color=colour, fill_opacity=1)
            front.align_to(back, LEFT).set_y(y)
            lab = Text(label, font_size=22).next_to(back, LEFT, buff=0.25)
            return VGroup(back, front, lab)
        bars = VGroup(bar(0.008, -2.35, "attention: 0.8%", ORANGE), bar(0.078, -2.85, "whole model: 7.8%", TEAL))
        b_note = Text("grey bar = Baseline B (256 tokens) = 100%", font_size=20, color=GREY_B)
        b_note.next_to(bars, DOWN, buff=0.18).align_to(bars[0][0], LEFT)
        cost_title = Text("C's cost relative to B", font_size=22, color=GREY_A).next_to(bars, UP, buff=0.15).align_to(bars[0][0], LEFT)

        self.add(frames, titles, sub_a, bars, b_note, cost_title)

        for i in EXAMPLES:
            view_a = gray_image(DATA["view_a"][i], SIDE).move_to(CENTRES[0])
            canvas = gray_image(DATA["canvas"][i], SIDE).move_to(CENTRES[1])
            probs = DATA["glance_probs"][i]
            heat = VGroup(*[Square(side_length=32 * PX, stroke_width=0, fill_color=ORANGE,
                                   fill_opacity=0.35 * float(probs[r, c]))
                            .move_to(canvas_point(32 * c + 16, 32 * r + 16)) for r in range(4) for c in range(4)])
            fx, fy = DATA["fixation"][i]
            tl = np.clip(np.round(np.array([fx, fy]) - FOVEA / 2), 0, 128 - FOVEA)   # same clamp as crop()
            win_c = canvas_point(tl[0] + FOVEA / 2, tl[1] + FOVEA / 2)
            arrow = Arrow(CENTRES[1], canvas_point(fx, fy), buff=0, color=RED, stroke_width=5,
                          max_tip_length_to_length_ratio=0.15)
            fovea_box = Square(side_length=FOVEA * PX, stroke_color=RED, stroke_width=6).move_to(win_c)
            crop = gray_image(DATA["crop"][i], FOVEA * PX).move_to(win_c)
            ok = DATA["pred"][i] == DATA["label"][i]
            verdict = VGroup(Text(f"pred = {DATA['pred'][i]}", font_size=28, color=GREEN if ok else RED),
                             Text(f"label = {DATA['label'][i]}", font_size=28, color=GREY_A)).arrange(RIGHT, buff=0.4)
            verdict.next_to(frames[2], DOWN, buff=0.12)

            self.play(FadeIn(view_a), FadeIn(canvas), FadeIn(heat), run_time=0.7)
            self.play(GrowArrow(arrow), run_time=0.7)
            self.play(Create(fovea_box), run_time=0.3)
            self.add(crop)
            self.play(crop.animate.move_to(CENTRES[2]).set(height=SIDE), run_time=0.9, rate_func=smooth)
            self.play(FadeIn(verdict), run_time=0.3)
            self.wait(0.7)
            self.play(*[FadeOut(m) for m in (view_a, canvas, heat, arrow, fovea_box, crop, verdict)], run_time=0.4)
