"""belief-update: one search on the cell-13 toy, active (greedy information gain) vs passive (random glimpses)."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

G, P_HIT, P_FA, T = 8, 0.85, 0.10, 12
SEED = 29                       # an episode close to the 400-episode averages (about 2 vs 3.9 bits)
CELLS = np.array([(i, j) for i in range(G) for j in range(G)])          # (row, col)
FOOT = (np.abs(CELLS[:, None] - CELLS[None]).max(-1) <= 1).astype(float)


def entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1)
    return float(-(p * np.log2(p)).sum())


def h2(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def eig(post: np.ndarray) -> np.ndarray:
    """I(Y; O_g) = H(O_g) - E_Y[H(O_g | Y)] for every 3x3 glimpse g."""
    m = FOOT @ post
    return h2(P_HIT * m + P_FA * (1 - m)) - (m * h2(P_HIT) + (1 - m) * h2(P_FA))


def episode(policy: str, target: int, rng: np.random.Generator) -> list[tuple[int, bool, np.ndarray]]:
    post, steps = np.full(G * G, 1 / G**2), []
    for _ in range(T):
        g = int(eig(post).argmax()) if policy == "eig" else int(rng.integers(G * G))
        o = rng.random() < (P_HIT if FOOT[g, target] else P_FA)
        like = np.where(FOOT[g] > 0, P_HIT if o else 1 - P_HIT, P_FA if o else 1 - P_FA)
        post = post * like / (post * like).sum()
        steps.append((g, bool(o), post.copy()))
    return steps


CELL = 0.5


class BeliefUpdate(Scene):
    def construct(self):
        target = int(np.random.default_rng(SEED).integers(G * G))
        runs = {"eig": episode("eig", target, np.random.default_rng(SEED + 1000)),
                "random": episode("random", target, np.random.default_rng(SEED + 2000))}
        centres = {"eig": np.array([-3.5, -0.35, 0]), "random": np.array([3.5, -0.35, 0])}
        titles = {"eig": "active: greedy information gain", "random": "passive: random glimpses"}

        def cell_pos(side: str, k: int) -> np.ndarray:
            r, c = CELLS[k]
            return centres[side] + np.array([(c - 3.5) * CELL, (3.5 - r) * CELL, 0])

        grids, glimpses, answers, readouts = {}, {}, {}, {}
        for side in ("eig", "random"):
            grids[side] = VGroup(*[Square(side_length=CELL, stroke_color=GREY_D, stroke_width=1,
                                          fill_color=TEAL, fill_opacity=1.0).move_to(cell_pos(side, k))
                                   for k in range(G * G)])
            title = Text(titles[side], font_size=24).next_to(grids[side], UP, buff=0.2)
            dot = Dot(cell_pos(side, target), radius=0.07, color=WHITE).set_z_index(5)
            glimpses[side] = Square(side_length=3 * CELL, stroke_color=ORANGE, stroke_width=5).move_to(
                centres[side]).set_stroke(opacity=0).set_z_index(4)
            answers[side] = Text("yes", font_size=26, color=ORANGE).next_to(grids[side], RIGHT, buff=0.15)
            answers[side].set_opacity(0)
            readouts[side] = Text("entropy: 6.00 bits", font_size=26).next_to(grids[side], DOWN, buff=0.25)
            self.add(grids[side], title, dot, glimpses[side], answers[side], readouts[side])

        def header_text(t: int) -> Text:
            return Text(f"glimpse {t} / 12", font_size=30).to_edge(UP, buff=0.2)

        def readout_text(side: str, h: float) -> Text:
            return Text(f"entropy: {h:.2f} bits", font_size=26).move_to(readouts[side])

        header = header_text(0)
        note = Text("white dot = hidden target   brighter = more likely", font_size=20, color=GREY_B)
        note.to_edge(DOWN, buff=0.2)
        self.add(header, note)
        self.wait(0.5)

        def block(side: str, g: int) -> Rectangle:
            ks = np.flatnonzero(FOOT[g])
            pts = np.array([cell_pos(side, k) for k in ks])
            lo, hi = pts.min(0) - CELL / 2, pts.max(0) + CELL / 2
            return Rectangle(width=hi[0] - lo[0], height=hi[1] - lo[1], stroke_color=ORANGE,
                             stroke_width=5).move_to((lo + hi) / 2).set_z_index(4)

        for t in range(T):
            look_anims, fill_anims = [], []
            for side in ("eig", "random"):
                g, o, post = runs[side][t]
                look_anims.append(Transform(glimpses[side], block(side, g)))
                new_ans = Text("yes" if o else "no", font_size=26, color=ORANGE).move_to(answers[side], aligned_edge=LEFT)
                look_anims.append(Transform(answers[side], new_ans))
                fill_anims += [sq.animate.set_fill(opacity=float(p / post.max()))
                               for sq, p in zip(grids[side], post)]
                fill_anims.append(Transform(readouts[side], readout_text(side, entropy(post))))
            look_anims.append(Transform(header, header_text(t + 1)))
            self.play(*look_anims, run_time=0.25)
            self.play(*fill_anims, run_time=0.35)

        self.wait(0.8)
        reset = []
        for side in ("eig", "random"):
            reset += [sq.animate.set_fill(opacity=1.0) for sq in grids[side]]
            reset += [glimpses[side].animate.set_stroke(opacity=0), answers[side].animate.set_opacity(0),
                      Transform(readouts[side], readout_text(side, 6.0))]
        reset.append(Transform(header, header_text(0)))
        self.play(*reset, run_time=1.0)                     # back to the opening frame for a seamless loop
