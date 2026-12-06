"""foveated-scaling: uniform sample count grows as R^2, a foveated (log-polar) one as ln R."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

K, R0 = 0.1, 10.0                       # spacing s(r) = k (r + r0): 1 px at the centre
R_LO, R_HI = 250.0, 2000.0


def n_uniform(r: float) -> float:
    return np.pi * r**2 / (K * R0) ** 2


def n_foveated(r: float) -> float:
    return 2 * np.pi / K**2 * (np.log(1 + r / R0) - r / (r + R0))


class FoveatedScaling(Scene):
    def construct(self):
        R = ValueTracker(R_LO)

        # ---- left: the foveated sampling grid for an image of radius R, drawn at fixed screen size
        centre, half = np.array([-3.7, 0.15, 0.0]), 2.35
        frame = Square(side_length=2 * half, color=GREY_D, stroke_width=1.5).move_to(centre)
        title_l = Text("foveated sampling grid", font_size=24).next_to(frame, UP, buff=0.12)

        def grid() -> VGroup:
            r_img = R.get_value()
            n_max = int(np.log((r_img + R0) / R0) / np.log(1 + K))
            radii = R0 * (1 + K) ** np.arange(1, n_max + 1) - R0          # (r_n + r0) grows by (1 + k) per ring
            g = VGroup(*[Circle(radius=max(r / r_img * half, 0.004), color=TEAL, stroke_width=1.1).move_to(centre)
                         for r in radii if r <= r_img])          # the image is a disc of radius R
            g.add(*[Line(centre, centre + half * np.array([np.cos(a), np.sin(a), 0]),
                         color=TEAL_E, stroke_width=0.8)
                    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
            return g

        rings = always_redraw(lambda: grid().set_stroke(opacity=0.9))

        r_lab = VGroup(MathTex("R =", font_size=30), DecimalNumber(R_LO, num_decimal_places=0, font_size=30),
                       Text("px", font_size=22)).arrange(RIGHT, buff=0.12)
        r_lab[1].add_updater(lambda m: m.set_value(R.get_value()))
        r_lab[2].add_updater(lambda m: m.next_to(r_lab[1], RIGHT, buff=0.12))   # keep 'px' clear of a growing number
        uni = VGroup(Text("uniform:", font_size=24, color=GREY_B),
                     DecimalNumber(n_uniform(R_LO), num_decimal_places=0, group_with_commas=True, font_size=30, color=GREY_B)
                     ).arrange(RIGHT, buff=0.15)
        fov = VGroup(Text("foveated:", font_size=24, color=ORANGE),
                     DecimalNumber(n_foveated(R_LO), num_decimal_places=0, group_with_commas=True, font_size=30, color=ORANGE)
                     ).arrange(RIGHT, buff=0.15)
        uni[1].add_updater(lambda m: m.set_value(n_uniform(R.get_value())))
        fov[1].add_updater(lambda m: m.set_value(n_foveated(R.get_value())))
        counters = VGroup(r_lab, uni, fov).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        counters.next_to(frame, DOWN, buff=0.15)

        # ---- right: sample count vs R on a log axis
        axes = Axes(x_range=[0, 2000, 500], y_range=[3, 8, 1], x_length=5.6, y_length=4.4,
                    y_axis_config={"scaling": LogBase(custom_labels=True), "font_size": 24, "include_numbers": True},
                    x_axis_config={"numbers_to_include": [500, 1000, 1500, 2000], "font_size": 22},
                    tips=False).move_to([3.3, -0.1, 0])
        x_lab = Text("image radius R (px)", font_size=22).next_to(axes.x_axis, DOWN, buff=0.35)
        y_lab = Text("samples", font_size=22).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.45)
        curve_u = axes.plot(n_uniform, x_range=[R_LO, R_HI], color=GREY_B, stroke_width=4)
        curve_f = axes.plot(n_foveated, x_range=[R_LO, R_HI], color=ORANGE, stroke_width=4)
        dot_u = always_redraw(lambda: Dot(axes.c2p(R.get_value(), n_uniform(R.get_value())), color=GREY_A, radius=0.08))
        dot_f = always_redraw(lambda: Dot(axes.c2p(R.get_value(), n_foveated(R.get_value())), color=ORANGE, radius=0.08))
        vline = always_redraw(lambda: DashedLine(axes.c2p(R.get_value(), 1e3), axes.c2p(R.get_value(), 1e8),
                                                 color=GREY_C, stroke_width=1.5))
        legend = VGroup(MathTex(r"N_{\text{uni}} \propto R^2", font_size=32, color=GREY_B),
                        MathTex(r"N_{\text{fov}} \propto \ln R", font_size=32, color=ORANGE)).arrange(RIGHT, buff=0.8)
        legend.to_edge(UP, buff=0.25).shift(RIGHT * 3.0)

        self.add(rings, frame, title_l, counters, axes, x_lab, y_lab, curve_u, curve_f, vline,
                 dot_u, dot_f, legend)
        self.wait(0.5)
        self.play(R.animate.set_value(R_HI), run_time=4.5, rate_func=smooth)
        self.wait(0.5)
        self.play(R.animate.set_value(R_LO), run_time=4.5, rate_func=smooth)
