"""logpolar-warp: zoom and rotation about the fixation are rigid shifts in (u, v); translation is not."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

R_MIN, R_MAX = 2.0, 64.0
U0, U1 = np.log(R_MIN), np.log(R_MAX)
LEFT_C = np.array([-3.55, -0.45, 0.0])
PX = 2.55 / R_MAX                     # image px -> scene units in the left panel
RIGHT_C = np.array([3.45, -0.45, 0.0])
RW, RH = 5.0, 5.1                     # right panel size in scene units


def f_strokes(n: int = 40) -> list[np.ndarray]:
    """An asymmetric 'F' (12 px tall) as dense polylines, centred at radius 20 px, angle 30 deg."""
    def seg(a, b):
        t = np.linspace(0, 1, n)[:, None]
        return np.array(a) * (1 - t) + np.array(b) * t
    strokes = [seg((0, -6), (0, 6)), seg((0, 6), (6, 6)), seg((0, 1), (4.5, 1))]
    centre = 20 * np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)]) - np.array([2.5, 0])
    return [s + centre for s in strokes]


F = f_strokes()


class LogpolarWarp(Scene):
    def construct(self):
        c = ValueTracker(1.0)      # zoom about the fixation
        phi = ValueTracker(0.0)    # rotation about the fixation
        tx = ValueTracker(0.0)     # translation in px (breaks the shift property)

        def transformed() -> list[np.ndarray]:
            ang = phi.get_value()
            rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            return [c.get_value() * s @ rot.T + np.array([tx.get_value(), 0.0]) for s in F]

        def to_left(p: np.ndarray) -> np.ndarray:
            return LEFT_C + np.c_[p * PX, np.zeros(len(p))]

        def to_right(p: np.ndarray) -> np.ndarray:
            r = np.hypot(p[:, 0], p[:, 1])
            v = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
            u = np.log(r)
            x = RIGHT_C[0] - RW / 2 + (u - U0) / (U1 - U0) * RW
            y = RIGHT_C[1] - RH / 2 + v / (2 * np.pi) * RH
            return np.c_[x, y, np.zeros(len(p))]

        def colour() -> ManimColor:
            return interpolate_color(YELLOW, RED, tx.get_value() / 12)

        # ---- left panel: image plane with the log-polar sampling grid
        left_box = Square(side_length=5.3, color=GREY_D, stroke_width=1.5).move_to(LEFT_C)
        rings = VGroup(*[Circle(radius=np.exp(u) * PX, color=GREY_B, stroke_width=1.2).move_to(LEFT_C)
                         for u in np.linspace(U0, U1, 9)])
        spokes = VGroup(*[Line(LEFT_C + R_MIN * PX * np.array([np.cos(a), np.sin(a), 0]),
                               LEFT_C + R_MAX * PX * np.array([np.cos(a), np.sin(a), 0]),
                               color=GREY_B, stroke_width=1.0)
                          for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
        cross = VGroup(Line(LEFT_C + 0.22 * LEFT, LEFT_C + 0.22 * RIGHT),
                       Line(LEFT_C + 0.22 * UP, LEFT_C + 0.22 * DOWN)).set_color(TEAL_A).set_stroke(width=3)
        left_title = Text("image (x, y)", font_size=26).next_to(left_box, UP, buff=0.12)

        # ---- right panel: (u, v) rectangle with the same grid as straight lines
        right_box = Rectangle(width=RW, height=RH, color=GREY_D, stroke_width=1.5).move_to(RIGHT_C)
        vlines = VGroup(*[Line([RIGHT_C[0] - RW / 2 + k * RW / 8, RIGHT_C[1] - RH / 2, 0],
                               [RIGHT_C[0] - RW / 2 + k * RW / 8, RIGHT_C[1] + RH / 2, 0],
                               color=GREY_B, stroke_width=1.2) for k in range(9)])
        hlines = VGroup(*[Line([RIGHT_C[0] - RW / 2, RIGHT_C[1] - RH / 2 + k * RH / 16, 0],
                               [RIGHT_C[0] + RW / 2, RIGHT_C[1] - RH / 2 + k * RH / 16, 0],
                               color=GREY_B, stroke_width=1.0) for k in range(16)])
        right_title = Text("log-polar (u, v)", font_size=26).next_to(right_box, UP, buff=0.12)
        u_lab = MathTex(r"u = \ln r", font_size=30).next_to(right_box, DOWN, buff=0.12)
        v_lab = MathTex(r"v = \theta", font_size=30).rotate(PI / 2).next_to(right_box, LEFT, buff=0.12)
        v_ticks = VGroup(MathTex("0", font_size=24).next_to(right_box.get_corner(DR), RIGHT, buff=0.1),
                         MathTex(r"2\pi", font_size=24).next_to(right_box.get_corner(UR), RIGHT, buff=0.1))

        eq = MathTex(r"(r,\theta)\mapsto(cr,\ \theta+\phi)", r"\ \Rightarrow\ ",
                     r"(u,v)\mapsto(u+\ln c,\ v+\phi)", font_size=36).to_edge(UP, buff=0.18)

        f_left = always_redraw(lambda: VGroup(*[
            VMobject(stroke_width=6, stroke_color=colour()).set_points_as_corners(to_left(s))
            for s in transformed()]))

        def right_pieces():
            pieces = VGroup()
            for s in transformed():
                pts = to_right(s)
                cuts = np.where(np.abs(np.diff(pts[:, 1])) > RH / 2)[0] + 1   # split where v wraps
                for part in np.split(pts, cuts):
                    if len(part) > 1:
                        pieces.add(VMobject(stroke_width=6, stroke_color=colour()).set_points_as_corners(part))
            return pieces
        f_right = always_redraw(right_pieces)

        du = VGroup(MathTex(r"\Delta u = \ln c =", font_size=30, color=YELLOW),
                    DecimalNumber(0, num_decimal_places=2, font_size=30, color=YELLOW)).arrange(RIGHT, buff=0.12)
        dv = VGroup(MathTex(r"\Delta v = \phi =", font_size=30, color=TEAL),
                    DecimalNumber(0, num_decimal_places=2, font_size=30, color=TEAL)).arrange(RIGHT, buff=0.12)
        readouts = VGroup(du, dv).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        readouts.next_to(right_box.get_corner(UL), DR, buff=0.12)
        readouts.add_background_rectangle(color="#0f1117", opacity=0.85, buff=0.08)
        du[1].add_updater(lambda m: m.set_value(np.log(c.get_value())))
        dv[1].add_updater(lambda m: m.set_value(phi.get_value()))
        warn = Text("translation: not a shift", font_size=26, color=RED).next_to(right_box, DOWN, buff=0.55)
        warn.set_opacity(0)
        warn.add_updater(lambda m: m.set_opacity(min(1.0, tx.get_value() / 6)))

        self.add(left_box, rings, spokes, cross, left_title, right_box, vlines, hlines, right_title,
                 u_lab, v_lab, v_ticks, eq, readouts, f_left, f_right, warn)
        self.wait(1.0)
        self.play(c.animate.set_value(2.0), run_time=2.5, rate_func=smooth)
        self.play(phi.animate.set_value(PI / 2), run_time=2.5, rate_func=smooth)
        self.play(tx.animate.set_value(12.0), run_time=1.5, rate_func=smooth)
        self.play(c.animate.set_value(1.0), phi.animate.set_value(0.0), tx.animate.set_value(0.0),
                  run_time=2.5, rate_func=smooth)
