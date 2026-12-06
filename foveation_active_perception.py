# %% Setup: pinned installs, imports, seeds
%pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "scikit-learn==1.6.1" "matplotlib==3.10.8"
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates, zoom
from sklearn.datasets import load_digits

SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | everything runs on CPU")

# %% Token and FLOP calculator
def vit_cost(n_tokens: int, dim: int = 768, depth: int = 12, mlp_ratio: int = 4,
             patch_px: int = 16 * 16 * 3) -> dict[str, float]:
    """Forward FLOPs (2 x multiply-adds) of a ViT encoder, split into attention scores vs everything else."""
    attn = depth * 2 * (2 * n_tokens**2 * dim)                  # QK^T and A.V: N^2 d MACs each
    linear = depth * 2 * ((4 + 2 * mlp_ratio) * n_tokens * dim**2)  # QKV + out proj (4Nd^2) + MLP (2rNd^2)
    linear += 2 * n_tokens * patch_px * dim                     # patch embedding
    return {"attn": attn, "linear": linear, "total": attn + linear}

PATCH = 16  # ViT-B/16
print(f"{'image':>11} | {'tokens':>6} | {'attention GFLOPs':>16} | {'total GFLOPs':>12} | attention share")
for h, w in [(224, 224), (384, 384), (1024, 1024), (2048, 2048), (2160, 3840)]:
    n = (h // PATCH) * (w // PATCH)
    c = vit_cost(n)
    print(f"{w:>5}x{h:<5} | {n:>6,} | {c['attn']/1e9:>16,.1f} | {c['total']/1e9:>12,.1f} | {c['attn']/c['total']:>15.0%}")

big, small = vit_cost(4096), vit_cost(576)
print(f"\n1024x1024 vs 384x384: tokens {4096/576:.2f}x -> attention {big['attn']/small['attn']:.1f}x, "
      f"whole model {big['total']/small['total']:.1f}x")
uni = vit_cost(1024)
for name, c in [("72 tokens, one joint pass", vit_cost(72)),
                ("36 + 36 tokens, two passes", {k: 2 * v for k, v in vit_cost(36).items()})]:
    print(f"{name:<27} vs 1,024 tokens: attention {c['attn']/uni['attn']:.2%} | "
          f"whole model {c['total']/uni['total']:.2%} ({uni['total']/c['total']:.0f}x cheaper)")

# %% Log-polar sampler and equivariance check
R_MIN, R_MAX, N_U, N_V, SIZE = 2.0, 64.0, 64, 64, 129   # r0 = 0 with an inner radius r_min avoids the singularity
u = np.linspace(np.log(R_MIN), np.log(R_MAX), N_U)
v = np.linspace(0, 2 * np.pi, N_V, endpoint=False)
U, V = np.meshgrid(u, v, indexing="ij")
C0 = SIZE // 2                                            # fixation at the image centre
BLOBS = np.random.default_rng(1).uniform([4, 0, 1.2, 0.4], [22, 2 * np.pi, 3.0, 1.0], size=(14, 4))

def scene(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic test image: 14 Gaussian blobs (radius, angle, width, brightness) around the fixation."""
    return sum(a * np.exp(-((x - r * np.cos(t))**2 + (y - r * np.sin(t))**2) / (2 * s * s)) for r, t, s, a in BLOBS)

def render(f) -> np.ndarray:
    yy, xx = (np.mgrid[:SIZE, :SIZE] - C0).astype(float)
    return f(xx, yy)

def to_logpolar(img: np.ndarray) -> np.ndarray:
    """Bilinearly sample the image on the (u, v) grid: x = x0 + e^u cos v, y = y0 + e^u sin v."""
    return map_coordinates(img, [C0 + np.exp(U) * np.sin(V), C0 + np.exp(U) * np.cos(V)], order=1)

def shift_peak(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Cross-correlate two (u, v) maps: circular in v (angle wraps), zero-padded in u (finite radius band)."""
    fa, fb = (np.fft.fft2(np.pad(z, ((0, N_U), (0, 0)))) for z in (a, b))
    corr = np.fft.ifft2(fb * np.conj(fa)).real
    iu, iv = np.unravel_index(corr.argmax(), corr.shape)
    du = (iu if iu < N_U else iu - 2 * N_U) * (u[1] - u[0])
    return du, iv * (v[1] - v[0]), corr.max() / np.sqrt((a**2).sum() * (b**2).sum())

views = {"original": scene, "zoom 2x": lambda x, y: scene(x / 2, y / 2),
         "rotate 90 deg": lambda x, y: scene(y, -x), "translate 12 px": lambda x, y: scene(x - 12, y)}
imgs = {k: render(f) for k, f in views.items()}
lps = {k: to_logpolar(im) for k, im in imgs.items()}
print(f"bin size du = {u[1]-u[0]:.3f}, dv = {v[1]-v[0]:.3f} | expected: zoom du = ln 2 = {np.log(2):.3f}, "
      f"rotation dv = pi/2 = {np.pi/2:.3f}")
for k in list(views)[1:]:
    du, dv, peak = shift_peak(lps["original"], lps[k])
    print(f"{k:<16} -> du = {du:+.3f}, dv = {dv:.3f}, normalised peak = {peak:.2f}")

# %% Log-polar sampling density and picture
ring_r = np.exp(u)                                         # every ring of the grid holds N_V samples
edges = np.exp(np.r_[u[::8] - (u[1] - u[0]) / 2, u[-1] + (u[1] - u[0]) / 2])
counts = np.histogram(np.repeat(ring_r, N_V), bins=edges)[0]
density = counts / (np.pi * np.diff(edges**2))             # samples per px^2 in each annulus
r_mid = np.sqrt(edges[:-1] * edges[1:])
slope = np.polyfit(np.log(r_mid), np.log(density), 1)[0]
print(f"density slope on log-log axes = {slope:.2f} (theory -2) | samples per px^2: "
      f"{density[0]:.2f} at r = {r_mid[0]:.1f} px vs {density[-1]:.3f} at r = {r_mid[-1]:.0f} px "
      f"({density[0]/density[-1]:.0f}x)")

fig, ax = plt.subplots(2, 5, figsize=(17, 6.8))
for j, k in enumerate(views):
    ax[0, j].imshow(imgs[k], cmap="magma"); ax[0, j].plot(C0, C0, "c+", ms=12); ax[0, j].set_title(k)
    ax[1, j].imshow(lps[k].T, cmap="magma", origin="lower", aspect="auto", extent=[u[0], u[-1], 0, 2 * np.pi])
    ax[1, j].set_xlabel("u = ln r"); ax[1, j].set_ylabel("v = angle (rad)")
ax[0, 4].imshow(imgs["original"], cmap="gray")
ax[0, 4].scatter(C0 + np.exp(U[::2, ::2]) * np.cos(V[::2, ::2]), C0 + np.exp(U[::2, ::2]) * np.sin(V[::2, ::2]), s=1, c="c")
ax[0, 4].set_title("log-polar sample points")
ax[1, 4].loglog(r_mid, density, "o", label="measured")
ax[1, 4].loglog(r_mid, density[0] * (r_mid / r_mid[0]) ** -2, "--", label="1/r^2")
ax[1, 4].set_xlabel("distance from fixation r (px)"); ax[1, 4].set_ylabel("samples per px^2"); ax[1, 4].legend()
plt.tight_layout(); plt.show()

# %% Needle canvas and token budgets
CANVAS, TARGET, FRAG, N_FRAG, FOVEA = 128, 16, 6, 8, 32
digits = load_digits()                                     # 1,797 8x8 digits bundled with scikit-learn
glyphs = np.stack([zoom(d / 16, TARGET / 8, order=1) for d in digits.images]).clip(0, 1).astype(np.float32)
perm = np.random.default_rng(SEED).permutation(len(glyphs))
train_pool, test_pool = perm[:1300], perm[1300:]           # test digits never appear in training

def make_batch(n: int, pool: np.ndarray, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
    """Canvases with one target digit plus clutter: 6x6 fragments of other digits (cluttered-MNIST style)."""
    x, y, ctr = np.zeros((n, 1, CANVAS, CANVAS), np.float32), np.zeros(n, np.int64), np.zeros((n, 2), np.float32)
    for i in range(n):
        for _ in range(N_FRAG):
            src, (sy, sx), (py, px) = glyphs[rng.choice(train_pool)], rng.integers(0, TARGET - FRAG, 2), rng.integers(0, CANVAS - FRAG, 2)
            np.maximum(x[i, 0, py:py + FRAG, px:px + FRAG], src[sy:sy + FRAG, sx:sx + FRAG], out=x[i, 0, py:py + FRAG, px:px + FRAG])
        k, (py, px) = rng.choice(pool), rng.integers(0, CANVAS - TARGET, 2)
        np.maximum(x[i, 0, py:py + TARGET, px:px + TARGET], glyphs[k], out=x[i, 0, py:py + TARGET, px:px + TARGET])
        y[i], ctr[i] = digits.target[k], (px + TARGET / 2, py + TARGET / 2)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ctr)

def view_A(x: torch.Tensor) -> torch.Tensor:       # 8x downsample -> 16x16 px, 2x2 patches = 64 tokens
    return F.interpolate(x, size=16, mode="area")

def view_glance(x: torch.Tensor) -> torch.Tensor:  # 4x downsample -> 32x32 px, 8x8 patches = 16 tokens
    return F.interpolate(x, size=32, mode="area")

def crop(x: torch.Tensor, centers: torch.Tensor, size: int = FOVEA) -> torch.Tensor:
    """Full-resolution size x size crop around each fixation (x, y), clamped to the canvas: 16 tokens of 8x8 px."""
    tl = (centers - size / 2).round().long().clamp(0, CANVAS - size)
    return torch.stack([img[:, r:r + size, c:c + size] for img, (c, r) in zip(x, tl.tolist())])

print(f"{'model':<22} | {'input seen':<27} | tokens | target size in its input")
print(f"{'A uniform, low-res':<22} | {'16x16 view, 2x2 patches':<27} | {64:>6} | {TARGET/8:.0f} px")
print(f"{'B uniform, full-res':<22} | {'128x128 canvas, 8x8 patches':<27} | {256:>6} | {TARGET} px")
print(f"{'C glance + fovea':<22} | {'32x32 view + 32x32 crop':<27} | {'16+16':>6} | {TARGET/4:.0f} px, then {TARGET} px")

# %% Foveated quadtree tiling and the three views
def foveated_tiles(fix: tuple[float, float], size: int = CANVAS, x0: int = 0, y0: int = 0) -> list[tuple[int, int, int]]:
    """Quadtree: split a tile while it is larger than the patch size allowed at its distance from the fixation."""
    d = math.dist(fix, (x0 + size / 2, y0 + size / 2))
    allowed = 8 if d < 24 else 16 if d < 48 else 32
    if size <= allowed:
        return [(x0, y0, size)]
    h = size // 2
    return [t for dx in (0, h) for dy in (0, h) for t in foveated_tiles(fix, h, x0 + dx, y0 + dy)]

x, y, ctr = make_batch(1, test_pool, np.random.default_rng(5))
tiles = foveated_tiles(tuple(ctr[0].tolist()))
sizes = {s: sum(t[2] == s for t in tiles) for s in (8, 16, 32)}
print(f"label {y.item()} at (x, y) = {tuple(ctr[0].int().tolist())}")
print(f"quadtree around the target: {len(tiles)} tokens ({sizes[8]} x 8px, {sizes[16]} x 16px, {sizes[32]} x 32px) "
      f"vs {(CANVAS // 8)**2} uniform 8px tokens")

fig, ax = plt.subplots(1, 5, figsize=(17, 3.8))
panels = [(x[0, 0], "canvas (B sees this)"), (view_A(x)[0, 0], "A: 16x16 view"),
          (view_glance(x)[0, 0], "C step 1: 32x32 glance"), (crop(x, ctr)[0, 0], "C step 2: 32x32 fovea crop"),
          (x[0, 0], "foveated quadtree tiling")]
for a, (im, title) in zip(ax, panels):
    a.imshow(im, cmap="gray"); a.set_title(title); a.axis("off")
for tx, ty, s in tiles:
    ax[4].add_patch(plt.Rectangle((tx - 0.5, ty - 0.5), s, s, fill=False, ec="c", lw=0.6))
plt.tight_layout(); plt.show()

# %% A tiny ViT that can find a needle
class Block(nn.Module):
    """Pre-norm transformer block with fused scaled-dot-product attention."""
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.n2(x))

class TinyViT(nn.Module):
    """Overlapping patchify -> 1 transformer block -> logsumexp-pooled per-token class logits, plus the tokens.

    Three choices keep a from-scratch ViT out of the 'predict chance forever' plateau on a needle task:
    each token sees a 2p x 2p window (stride p), the attention output starts at zero so the block begins
    as a per-token detector, and logsumexp pooling lets the few target tokens dominate instead of being
    averaged away among hundreds of background tokens.
    """
    def __init__(self, img: int, patch: int, dim: int = 64, heads: int = 4, n_cls: int = 10) -> None:
        super().__init__()
        self.embed = nn.Conv2d(1, dim, 2 * patch, patch, padding=patch // 2)
        self.pos = nn.Parameter(torch.randn(1, (img // patch) ** 2, dim) * 0.02)
        self.block, self.norm, self.head = Block(dim, heads), nn.LayerNorm(dim), nn.Linear(dim, n_cls)
        nn.init.zeros_(self.block.proj.weight); nn.init.zeros_(self.block.proj.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.norm(self.block(self.embed(x).flatten(2).transpose(1, 2) + self.pos))
        return self.head(t).logsumexp(1), t

def tiny_flops(n_tokens: int, patch: int) -> float:
    return vit_cost(n_tokens, dim=64, depth=1, mlp_ratio=2, patch_px=(2 * patch) ** 2)["total"]

def train(model: nn.Module, loss_fn, steps: int, batch: int = 64, lr: float = 2e-3, seed: int = 0) -> float:
    """AdamW + cosine schedule on freshly generated canvases; returns wall-clock seconds."""
    rng, opt = np.random.default_rng(seed), torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    sched, t0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps), time.time()
    for _ in range(steps):
        loss = loss_fn(model, *make_batch(batch, train_pool, rng))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return time.time() - t0

# %% Baselines A and B (tiny ViT)
TEST_X, TEST_Y, TEST_C = make_batch(500, test_pool, np.random.default_rng(123))
STEPS = 900
results = {}
for name, view, model, (n_tok, ppx) in [("A uniform 16x16", view_A, TinyViT(16, 2), (64, 2)),
                                        ("B uniform 128x128", lambda z: z, TinyViT(128, 8), (256, 8))]:
    secs = train(model, lambda m, x, y, c, view=view: F.cross_entropy(m(view(x))[0], y), STEPS)
    with torch.no_grad():
        acc = (model(view(TEST_X))[0].argmax(1) == TEST_Y).float().mean().item()
    results[name] = (n_tok, acc, tiny_flops(n_tok, ppx), secs)
    print(f"{name:<18} | {n_tok:>4} tokens | test acc {acc:6.1%} | {tiny_flops(n_tok, ppx)/1e6:6.1f} MFLOPs/canvas | train {secs:5.1f}s")

# %% Model C: a coarse glance and a foveal reader
CELL = CANVAS // 4                                         # each glance token covers a 32x32 px canvas cell
cell_centres = torch.stack(torch.meshgrid(torch.arange(4), torch.arange(4), indexing="xy"), -1).reshape(16, 2) * CELL + CELL / 2

class Glance(nn.Module):
    """Coarse 16-token pass -> per-token 'target is here' logit and an (dx, dy) offset inside that token's cell."""
    def __init__(self) -> None:
        super().__init__()
        self.vit, self.head = TinyViT(32, 8), nn.Linear(64, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.vit(view_glance(x))[1])
        return out[..., 0], out[..., 1:].tanh() / 2

    def fixate(self, x: torch.Tensor) -> torch.Tensor:
        logit, off = self(x)
        k = logit.argmax(1)
        return cell_centres[k] + off[torch.arange(len(x)), k] * CELL

def glance_loss(m: Glance, x: torch.Tensor, y: torch.Tensor, ctr: torch.Tensor) -> torch.Tensor:
    ij = (ctr // CELL).long()
    k = ij[:, 1] * 4 + ij[:, 0]                             # which coarse token holds the target centre
    logit, off = m(x)
    return F.cross_entropy(logit, k) + 10 * F.mse_loss(off[torch.arange(len(x)), k], (ctr - cell_centres[k]) / CELL)

def fovea_loss(m: TinyViT, x: torch.Tensor, y: torch.Tensor, ctr: torch.Tensor) -> torch.Tensor:
    jitter = (torch.rand_like(ctr) - 0.5) * 12              # +-6 px, so the reader tolerates imperfect fixations
    return F.cross_entropy(m(crop(x, ctr + jitter))[0], y)

# %% Model C with supervised fixation
glance, fovea = Glance(), TinyViT(FOVEA, 8)
secs = train(glance, glance_loss, STEPS, seed=1) + train(fovea, fovea_loss, STEPS, seed=2)
with torch.no_grad():
    fix = glance.fixate(TEST_X)
    pred = fovea(crop(TEST_X, fix))[0].argmax(1)
err = (fix - TEST_C).abs()
inside = (err <= (FOVEA - TARGET) / 2).all(1)              # whole digit lands inside the 32x32 fovea
acc, flops = (pred == TEST_Y).float().mean().item(), 2 * tiny_flops(16, 8)
n_b, acc_b, flops_b, _ = results["B uniform 128x128"]
print(f"fixation error: median {err.norm(dim=1).median():.1f} px | digit fully inside fovea: {inside.float().mean():.1%}")
print(f"{'C glance + fovea':<18} | {32:>4} tokens | test acc {acc:6.1%} | {flops/1e6:6.1f} MFLOPs/canvas | train {secs:5.1f}s")
miss = f"{(pred == TEST_Y)[~inside].float().mean():.1%} on {(~inside).sum()} misses" if (~inside).any() else "no misses on this test set"
print(f"accuracy when the fovea lands on the digit: {(pred == TEST_Y)[inside].float().mean():.1%} | when it misses: {miss}")
attn_c, attn_b = 2 * vit_cost(16, 64, 1, 2)["attn"], vit_cost(n_b, 64, 1, 2)["attn"]
print(f"C vs B: attention {attn_c/attn_b:.1%} | whole model {flops/flops_b:.1%} | accuracy {acc - acc_b:+.1%} points")

Path("animations").mkdir(exist_ok=True)                     # saved for the saccade animation
with torch.no_grad():
    probs = glance(TEST_X[:12])[0].softmax(1).reshape(-1, 4, 4).numpy()
np.savez_compressed("animations/saccade_rollout_data.npz", canvas=TEST_X[:12, 0].numpy(), view_a=view_A(TEST_X[:12])[:, 0].numpy(),
                    glance_probs=probs, fixation=fix[:12].numpy(), target=TEST_C[:12].numpy(),
                    crop=crop(TEST_X[:12], fix[:12])[:, 0].numpy(), pred=pred[:12].numpy(), label=TEST_Y[:12].numpy())

# %% REINFORCE: a baseline cuts gradient variance
SUB = torch.tensor([(-1, -1), (1, -1), (-1, 1), (1, 1)]) * CELL / 4
ACTIONS = (cell_centres[:, None, :] + SUB[None]).reshape(-1, 2)   # 16 tokens x 4 sub-positions = 64 fixations, 16 px apart

class Policy(nn.Module):
    """Same coarse 16-token glance, but it outputs a categorical distribution over 64 fixation points."""
    def __init__(self) -> None:
        super().__init__()
        self.vit, self.head = TinyViT(32, 8), nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.vit(view_glance(x))[1]).reshape(len(x), -1)

fovea.eval()
def reward(x: torch.Tensor, y: torch.Tensor, fix: torch.Tensor) -> torch.Tensor:
    """log p(correct digit) from the frozen fovea reader: no location labels are used."""
    with torch.no_grad():
        return F.log_softmax(fovea(crop(x, fix))[0], 1)[torch.arange(len(y)), y]

def pg_loss(pol: Policy, x: torch.Tensor, y: torch.Tensor, baseline: float | None) -> tuple[torch.Tensor, ...]:
    dist = torch.distributions.Categorical(logits=pol(x))
    a = dist.sample()
    r = reward(x, y, ACTIONS[a])
    adv = r - baseline if baseline is not None else r
    return -(adv * dist.log_prob(a)).mean(), r, a  # surrogate whose gradient is the score-function estimate of -grad E[R]

torch.manual_seed(3)
pol0, rng = Policy(), np.random.default_rng(3)
x0, y0, _ = make_batch(256, train_pool, rng)
with torch.no_grad():
    b0 = reward(x0, y0, ACTIONS[torch.distributions.Categorical(logits=pol0(x0)).sample()]).mean().item()
grads = {False: [], True: []}
for _ in range(16):
    x, y, _ = make_batch(64, train_pool, rng)
    for use_b in grads:
        torch.manual_seed(len(grads[use_b]))                # same sampled actions for both estimators
        g = torch.autograd.grad(pg_loss(pol0, x, y, b0 if use_b else None)[0], list(pol0.parameters()), allow_unused=True)
        grads[use_b].append(torch.cat([gi.flatten() for gi in g if gi is not None]))  # the ViT's class head is unused here
var = {k: torch.stack(v).var(0).sum().item() for k, v in grads.items()}
print(f"gradient variance at init: no baseline {var[False]:.3g} | baseline b = {b0:.2f}: {var[True]:.3g} "
      f"({var[False]/var[True]:.0f}x lower)")

# %% Model C with REINFORCE fixation
def train_reinforce(use_baseline: bool, steps: int = 1200, seed: int = 4) -> tuple[Policy, np.ndarray]:
    """Learn where to look from the reader's log-likelihood alone; log the fovea hit rate per batch."""
    torch.manual_seed(seed)
    rng, pol, b = np.random.default_rng(seed), Policy(), math.log(0.1)   # start b at chance-level log-likelihood
    opt, hits = torch.optim.Adam(pol.parameters(), 1e-3), []
    for _ in range(steps):
        x, y, ctr = make_batch(64, train_pool, rng)
        loss, r, a = pg_loss(pol, x, y, b if use_baseline else None)
        opt.zero_grad(); loss.backward(); opt.step()
        b = 0.9 * b + 0.1 * r.mean().item()                               # running-mean baseline
        hits.append(((ACTIONS[a] - ctr).abs() <= (FOVEA - TARGET) / 2).all(1).float().mean().item())
    return pol, np.array(hits)

curves = {}
for use_b, name in [(False, "REINFORCE, no baseline"), (True, "REINFORCE + baseline")]:
    t0 = time.time()
    pol, curves[name] = train_reinforce(use_b)
    with torch.no_grad():
        fix_rl = ACTIONS[pol(TEST_X).argmax(1)]
        acc_rl = (fovea(crop(TEST_X, fix_rl))[0].argmax(1) == TEST_Y).float().mean().item()
    hit_rl = ((fix_rl - TEST_C).abs() <= (FOVEA - TARGET) / 2).all(1).float().mean().item()
    smooth = np.convolve(curves[name], np.ones(50) / 50, "valid")
    first = int(np.argmax(smooth >= 0.8)) + 50 if (smooth >= 0.8).any() else None
    print(f"{name:<23} | test hit rate {hit_rl:6.1%} | test acc {acc_rl:6.1%} | "
          f"steps to 80% hit rate: {first if first else 'never'} | {time.time() - t0:4.1f}s")

for name, h in curves.items():
    plt.plot(np.convolve(h, np.ones(50) / 50, "valid"), label=name)
plt.axhline(inside.float().mean().item(), ls="--", c="k", label=f"supervised glance ({STEPS} steps, with labels)")
plt.axhline(1 / 16, ls=":", c="gray", label="random fixation (approx.)")
plt.xlabel("training step (batch of 64)"); plt.ylabel("fovea hit rate (50-step mean)"); plt.legend(); plt.ylim(0, 1.02)
plt.show()

# %% Greedy expected-information-gain search toy
G, P_HIT, P_FA, T, EPISODES = 8, 0.85, 0.10, 12, 400
cells_xy = np.array([(i, j) for i in range(G) for j in range(G)])
footprint = (np.abs(cells_xy[:, None] - cells_xy[None]).max(-1) <= 1).astype(float)  # a glimpse sees a 3x3 block

def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log2(p)).sum(-1)

def h2(p: np.ndarray) -> np.ndarray:
    return entropy(np.stack([p, 1 - p], -1))

def eig(post: np.ndarray) -> np.ndarray:
    """I(Y; O_g) = H(O_g) - E_Y[H(O_g | Y)] in bits, for every glimpse position g at once."""
    m = footprint @ post                                   # posterior mass inside each glimpse
    return h2(P_HIT * m + P_FA * (1 - m)) - (m * h2(P_HIT) + (1 - m) * h2(P_FA))

def run(policy, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    target, post, ent = rng.integers(G * G), np.full(G * G, 1 / G**2), [np.log2(G * G)]
    for _ in range(T):
        g = policy(post, rng)
        o = rng.random() < (P_HIT if footprint[g, target] else P_FA)       # noisy "is it here?" detector
        like = np.where(footprint[g] > 0, P_HIT if o else 1 - P_HIT, P_FA if o else 1 - P_FA)
        post = post * like / (post * like).sum()                          # Bayes update
        ent.append(entropy(post))
    return np.array(ent), post.argmax() == target

policies = {"greedy EIG": lambda p, r: int(eig(p).argmax()),
            "look at most likely": lambda p, r: int(p.argmax()),
            "random": lambda p, r: int(r.integers(G * G))}
for name, policy in policies.items():
    rng = np.random.default_rng(0)                         # same episodes for every policy
    res = [run(policy, rng) for _ in range(EPISODES)]
    ent, found = np.mean([e for e, _ in res], 0), np.mean([f for _, f in res])
    print(f"{name:<20} entropy after 0/4/8/12 glimpses: {ent[0]:.2f} / {ent[4]:.2f} / {ent[8]:.2f} / {ent[12]:.2f} bits"
          f" | target found: {found:.0%}")
    plt.plot(ent, marker="o", ms=3, label=name)
plt.xlabel("glimpses"); plt.ylabel("posterior entropy over target location (bits)"); plt.legend(); plt.show()
