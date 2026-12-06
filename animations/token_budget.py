"""token-budget: a quadtree tiling that follows the gaze keeps the token count near 50; a uniform grid needs 256."""
import math

from manim import *
import numpy as np

config.background_color = "#0f1117"

CANVAS = 128
SIDE = 5.6                                   # canvas side in scene units
PX = SIDE / CANVAS
C0 = np.array([-2.2, -0.15, 0.0])            # canvas centre in the scene
FIXATIONS = [(109, 70), (28, 30), (60, 100)]
COLOURS = {8: TEAL, 16: "#5B7CFF", 32: GREY_B}   # 16 px in a deeper blue so it reads apart from TEAL


def foveated_tiles(fix, size=CANVAS, x0=0, y0=0):
    """Same rule as cell 6: split a tile while it is larger than the patch size allowed at its distance."""
    d = math.dist(fix, (x0 + size / 2, y0 + size / 2))
    allowed = 8 if d < 24 else 16 if d < 48 else 32
    if size <= allowed:
        return [(x0, y0, size)]
    h = size // 2
    return [t for dx in (0, h) for dy in (0, h) for t in foveated_tiles(fix, h, x0 + dx, y0 + dy)]


def to_scene(x: float, y: float) -> np.ndarray:
    """Canvas pixel (x right, y down) -> scene point."""
    return C0 + np.array([(x - CANVAS / 2) * PX, -(y - CANVAS / 2) * PX, 0.0])


def tiling(fix) -> VGroup:
    tiles = sorted(foveated_tiles(fix), key=lambda t: -t[2])        # large first, small drawn on top
    return VGroup(*[Square(side_length=s * PX, stroke_color=COLOURS[s], stroke_width=2.2 if s == 8 else 1.6)
                    .move_to(to_scene(x + s / 2, y + s / 2)) for x, y, s in tiles])


class TokenBudget(Scene):
    def construct(self):
        rng = np.random.default_rng(3)
        canvas = Square(side_length=SIDE, fill_color="#05060a", fill_opacity=1, stroke_color=GREY_D,
                        stroke_width=1.5).move_to(C0)
        clutter = VGroup(*[Square(side_length=6 * PX, fill_color=GREY_C, fill_opacity=0.55, stroke_width=0)
                           .move_to(to_scene(*rng.uniform(8, 120, 2))) for _ in range(9)])
        targets = VGroup(*[RoundedRectangle(width=10 * PX, height=14 * PX, corner_radius=0.05, fill_color=WHITE,
                                            fill_opacity=0.85, stroke_width=0).move_to(to_scene(*f))
                           for f in FIXATIONS])

        fix = [ValueTracker(FIXATIONS[0][0]), ValueTracker(FIXATIONS[0][1])]
        cross = always_redraw(lambda: VGroup(
            Line(LEFT * 0.22, RIGHT * 0.22), Line(UP * 0.22, DOWN * 0.22), Circle(radius=0.13)
        ).set_stroke(ORANGE, width=3.5).move_to(to_scene(fix[0].get_value(), fix[1].get_value())))

        tiles = tiling(FIXATIONS[0])
        n_tok = Integer(len(foveated_tiles(FIXATIONS[0])), font_size=44, color=ORANGE)
        counter = VGroup(Text("foveated tokens:", font_size=30), n_tok).arrange(RIGHT, buff=0.2)
        uniform = Text("uniform 8 px grid: 256 tokens", font_size=26, color=GREY_B)
        legend = VGroup(*[VGroup(Square(side_length=0.28, stroke_color=COLOURS[s], stroke_width=3),
                                 Text(f"{s} px patch", font_size=24)).arrange(RIGHT, buff=0.18)
                          for s in (8, 16, 32)]).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        rule = Text("patch size grows with\ndistance from the gaze", font_size=22, color=GREY_A, line_spacing=0.9)
        panel = VGroup(counter, uniform, legend, rule).arrange(DOWN, aligned_edge=LEFT, buff=0.42)
        panel.next_to(canvas, RIGHT, buff=0.6).align_to(canvas, UP).shift(DOWN * 0.3)
        title = Text("Foveated quadtree tokens follow the gaze", font_size=32).to_edge(UP, buff=0.25)

        self.add(canvas, clutter, targets, tiles, cross, panel, title)
        self.wait(1.5)
        for nxt in FIXATIONS[1:] + FIXATIONS[:1]:
            self.play(fix[0].animate.set_value(nxt[0]), fix[1].animate.set_value(nxt[1]),
                      run_time=1.0, rate_func=smooth)
            new_tiles = tiling(nxt)
            new_n = Integer(len(foveated_tiles(nxt)), font_size=44, color=ORANGE).move_to(n_tok, aligned_edge=LEFT)
            self.play(FadeOut(tiles), FadeIn(new_tiles), Transform(n_tok, new_n), run_time=0.5)
            tiles = new_tiles
            self.wait(1.5)
