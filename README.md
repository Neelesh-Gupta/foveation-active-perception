# Foveation and active perception: a two-glance classifier on a needle-in-a-canvas task

A Vision Transformer (ViT) cuts an image into a grid of patches and spends the same compute on every patch, even empty ones. This experiment tests the alternative the human eye uses: look at a blurred version of the whole image first, then look closely only where it matters. It builds a small model that takes a coarse glance at a 128×128 image, decides where a tiny handwritten digit is, cuts out a sharp 32×32 window around that spot and reads the digit from the window alone. It compares that model with two ordinary ViTs, one that sees the whole image at low resolution and one that sees all of it at full resolution, and then asks how the model can learn where to look without being told.

## What the code does

1. Counts the tokens and the compute (FLOPs, floating-point operations) a standard ViT needs at different image sizes.
2. Builds a log-polar sampling grid (dense near the point of gaze, sparse far away) and checks its geometry numerically.
3. Generates a synthetic task: one 16×16 digit hidden among clutter on a 128×128 canvas.
4. Trains three small transformers on it, two uniform baselines and the two-glance model, and compares accuracy and FLOPs.
5. Trains the "where to look" step with REINFORCE (learning from reward, without location labels), and compares three search strategies on a toy problem using expected information gain.

## Blog post

[Why uniform pixel grids don't scale: The logic behind Foveation and Active Perception](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/foveation-active-perception/)

## Words used here

| Term | Meaning |
|---|---|
| Token | One image patch turned into a vector; a transformer's cost grows with the number of tokens |
| FLOPs | Floating-point operations, used here as the measure of compute; counted with a formula, not timed |
| Attention cost | The part of a transformer's compute that compares every token with every other one; grows with the square of the token count |
| Fovea | The small central part of the eye that sees sharply; here, the sharp 32×32 window |
| Fixation, gaze | The point the model chooses to look at |
| Log-polar coordinates | Coordinates made of log-distance from the gaze, u = ln r, and angle, v = θ |
| Model A | Uniform ViT on the canvas shrunk to 16×16 (64 tokens) |
| Model B | Uniform ViT on the full 128×128 canvas (256 tokens) |
| Model C | Two-glance model: a 16-token coarse glance, then a 16-token sharp crop (32 tokens in total) |
| Hit rate | How often the whole digit lands inside the 32×32 crop |
| REINFORCE | A way to train a choice (here, where to look) from a reward, without differentiating through the choice |
| Baseline (in REINFORCE) | A number subtracted from the reward to make training less noisy |
| Entropy (bits) | How uncertain a belief is; 6 bits means 64 equally likely places |
| Expected information gain (EIG) | How much a look is expected to reduce the entropy |

## How it works

![Model C compared with Model B](results/two-glance-pipeline.png)

*Diagram (illustration). Top: Model C shrinks the canvas to a 32×32 glance (16 tokens), predicts where the digit is, cuts a sharp 32×32 crop at that point (16 tokens) and classifies the crop. Bottom: Model B reads the whole canvas as 256 tokens. The labels give the token counts and the compute per image: 3.3 MFLOPs for C and 41.9 MFLOPs for B.*

![The active perception loop](results/active-perception-loop.png)

*Diagram (illustration). The loop that every foveated system runs: take a sample that is sharp only around the gaze, update the belief about the answer, then either answer or choose where to look next. The dashed boxes name the parts of this code that implement each step.*

![Passive versus active perception](results/passive-vs-active.png)

*Diagram (illustration). Left: a passive system receives every pixel and interprets it once. Right: an active system decides where to look, takes a small look, updates its belief with Bayes' rule and repeats until it is confident or runs out of looks.*

![A simulated foveated view of text](results/foveated-view.gif)

*Animation (illustration, not measured data). A paragraph blurred more the further it is from the orange ring, which marks the gaze. As the ring moves from word to word, the readable region moves with it.*

![Foveated versus uniform sample counts](results/foveated-scaling.gif)

*Animation (computed from a formula). Left: a log-polar sampling grid for an image of radius R. Right: on a log scale, the number of samples a uniform grid needs (grey) and a foveated grid needs (orange) as R grows from 250 to 2,000 pixels, with a central spacing of 1 pixel. The uniform count rises from about 196,000 to 12.6 million; the foveated count rises from about 1,400 to 2,700.*

## What each part of the code does

The parts below follow the cells of `foveation_active_perception.py` (and the same cells in the notebook) in order. All printed numbers are in `results/foveation_active_perception_outputs.txt`.

### Part 1: setup

Pins package versions, imports libraries and fixes random seeds. Everything runs on CPU.

### Part 2: token and FLOP calculator

Counts tokens, attention FLOPs and whole-model FLOPs for ViT-B/16 at five image sizes, using the formulas in the blog post.

**Result:**

| Image | Tokens | Attention share of compute |
|---|---|---|
| 224×224 | 196 | 4% |
| 384×384 | 576 | 11% |
| 1024×1024 | 4,096 | 47% |
| 3840×2160 (4K) | 32,400 | 87% |

Going from 384×384 to 1024×1024 multiplies attention by 50.6 and the whole model by 11.9. A 72-token model compared with a 1,024-token model needs 0.49% of the attention but 5.85% of the whole-model compute, so it is about 17× cheaper overall, not 200×.

### Part 3: log-polar sampler and shift check

Samples a test image (random blurred blobs) on a log-polar grid around the gaze, then checks whether zooming and rotating the image become simple shifts of the log-polar picture.

![Log-polar zoom, rotation and translation, and sampling density](results/logpolar-warp.gif)

*Animation (illustration). Left: an image with the log-polar grid around the gaze. Right: the same image unrolled into log-polar coordinates. Zooming or rotating the letter F around the gaze only slides its unrolled copy; moving it sideways bends the copy out of shape (red).*

**Result:** a 2× zoom shifts the picture by 0.715 along u (theory: ln 2 = 0.693; the grid step is 0.055, so this is within half a step). A 90° rotation shifts it by exactly 1.571 along v (theory: π/2). Both match almost perfectly (normalised peaks 0.99 and 1.00). A 12-pixel sideways move gives only a weak match (0.70), because it distorts the picture instead of shifting it.

### Part 4: sampling density

Measures how many grid samples fall on each pixel at different distances from the gaze.

![Log-polar views of four scenes and the sampling density](results/logpolar_shift_and_sampling_density.png)

*Plot (measured from the code). Top row: the test scene in four versions (original, zoomed 2×, rotated 90°, shifted 12 px), with the gaze marked by a cross; the rightmost panel shows where the grid samples the image. Bottom row: each version unrolled into log-polar coordinates; the zoomed and rotated versions are shifted copies of the original, the shifted one is not. Bottom right: samples per pixel against distance from the gaze, on log-log axes; the points fall on a line of slope −2.*

**Result:** the fitted slope is −2.00 (theory: −2). Near the gaze the grid places 30.50 samples per pixel, at 53 pixels away it places 0.064, a 474× difference.

### Part 5: the needle-in-a-canvas task

Builds the canvases: one 16×16 digit from scikit-learn's built-in digits dataset at a random position, plus eight 6×6 fragments of other digits as clutter. Test digits never appear in training.

**Result:**

| Model | What it sees | Tokens | Digit size in its input |
|---|---|---|---|
| A | 16×16 shrunken canvas | 64 | 2 px |
| B | full 128×128 canvas | 256 | 16 px |
| C | 32×32 glance, then 32×32 crop | 16 + 16 | 4 px, then 16 px |

### Part 6: the three views and a foveated tiling

Draws one test canvas as each model sees it, and splits the canvas into patches that are small near the digit and large elsewhere (a quadtree).

![One canvas seen by each model, and a quadtree tiling](results/three_views_and_quadtree_tiling.png)

*Plot (measured from the code). From left to right: the full canvas (what Model B sees), Model A's 16×16 view where the digit is a few bright pixels, Model C's coarse glance where the digit is an unreadable blob, Model C's sharp crop where it is clearly a 4, and the quadtree tiling with small patches around the digit.*

![The tiling following the gaze](results/token-budget.gif)

*Animation (illustration of the same tiling rule). As the gaze (orange crosshair) moves between three places, the small patches follow it. The total stays at 49 to 55 tokens, against 256 for a uniform grid at the fine resolution.*

**Result:** the digit is a 4 at (109, 70). The quadtree uses 52 tokens (28 of 8 px, 13 of 16 px, 11 of 32 px) instead of 256.

### Part 7: a small transformer

Defines the shared model: one transformer block, width 64, 4 attention heads. Three changes let it learn a task where the digit covers only a few patches: overlapping patches, an attention output that starts at zero, and logsumexp pooling (a smooth maximum over patches). None of them changes the token count or the attention cost. This part prints nothing.

### Part 8: baselines A and B

Trains Models A and B for 900 steps each and tests them on 500 canvases.

**Result:**

| Model | Tokens | Test accuracy | MFLOPs per image | Training time |
|---|---|---|---|---|
| A | 64 | 27.0% | 5.4 | 40.2 s |
| B | 256 | 80.6% | 41.9 | 140.0 s |

Chance is 10%. Training time includes making the canvases and was measured once on a laptop CPU.

### Part 9: Model C's two networks

Defines the glance network (predicts which of 16 cells holds the digit, plus an offset inside the cell) and the reader network (classifies the crop). This part prints nothing.

### Part 10: Model C with a supervised glance

Trains both networks for 900 steps each, using the known digit locations to train the glance, then runs glance, crop and read on the 500 test canvases. It also saves 12 example runs to `animations/saccade_rollout_data.npz`.

![Three example runs of Model C](results/saccade-rollout.gif)

*Animation (made from three of the saved test runs). Left: Model A's view. Middle: the canvas, with the glance's guess shaded orange, a red arrow for the jump of gaze and a red square for the crop. Right: the crop as the reader sees it, with the predicted and true labels (green if correct, red if wrong; the third example, a 9, is read as a 1). The bars compare Model C's compute with Model B's.*

**Result:** the median fixation error is 1.2 px and the digit lands fully inside the crop on all 500 test canvases. Model C reaches 81.2% accuracy with 32 tokens and 3.3 MFLOPs per image, against Model B's 80.6% with 256 tokens and 41.9 MFLOPs. With 500 test images the difference of 0.6 points is within noise (about ±1.8 points), so the two models tie. Model C uses 0.8% of Model B's attention compute and 7.8% of its total compute.

### Part 11: REINFORCE and the baseline

Turns the glance into a policy that picks one of 64 fixation points and is rewarded by how confident the reader is in the correct digit. No location labels are used. It measures how noisy the training signal is with and without a baseline.

**Result:** the average reward at the start is −4.00. Subtracting it as a baseline lowers the gradient variance from 358 to 106, about 3×.

### Part 12: learning where to look with REINFORCE

Trains the policy for 1,200 steps, once without and once with a baseline, and tracks the hit rate.

![Hit rate during REINFORCE training](results/reinforce_fovea_hit_rate.png)

*Plot (measured from the code). Fraction of each training batch where the whole digit lands inside the crop, averaged over 50 steps. Blue: REINFORCE without a baseline. Orange: with a baseline. Dashed line at the top: the supervised glance from part 10 (100%). Dotted line near the bottom: random looking.*

**Result:**

| Training | Test hit rate | Test accuracy | Steps to reach 80% hit rate |
|---|---|---|---|
| REINFORCE, no baseline | 90.0% | 81.8% | 381 |
| REINFORCE with baseline | 92.2% | 83.0% | 356 |

Both runs learn where to look without being told, and reach accuracy close to Model B and the supervised Model C. They stop below the supervised glance's 100% hit rate. The baseline makes little difference on this task. These are single training runs.

### Part 13: searching with expected information gain

A toy search: a target hides in one of 64 cells, each look checks a 3×3 block and gets a noisy yes or no (85% correct when the target is there, 10% false alarms otherwise). Three strategies get 12 looks each over the same 400 searches.

![Uncertainty left after each look](results/information_gain_search_entropy.png)

*Plot (measured from the code). Average remaining uncertainty about the target's location (in bits) after each look, over 400 searches. Blue: choose each look by expected information gain. Orange: look at the single most likely cell. Green: look at random. Lower is better.*

![One example search](results/belief-update.gif)

*Animation (one simulated search, using the same rules). Each grid shows the belief about where the target (white dot) is; brighter means more likely. The orange square is the next look and the label is the noisy answer. The left searcher uses expected information gain, the right one looks at random. In this example they end at 1.78 and 3.81 bits.*

**Result:**

| Strategy | Uncertainty after 12 looks | Target found |
|---|---|---|
| Expected information gain | 1.98 bits | 62% |
| Look at most likely | 3.82 bits | 14% |
| Random | 3.85 bits | 20% |

### Background diagram

![Three ways to train a gaze policy](results/glance-training-paradigms.png)

*Diagram (illustration). Three ways to learn where to look, each with its main advantage (green) and drawback (red): a soft, differentiable glimpse; a hard crop trained with REINFORCE; and a vision-language model that asks for a zoomed crop.*

## Limits

- The task is small and easy: one digit, sparse clutter, a 128×128 canvas and one-block transformers. The accuracy numbers are specific to it.
- The 512×512 and 1,024-token comparison appears only in the FLOP calculator (part 2); a 1,024-token model was too slow to train on a laptop CPU.
- Compute is counted with formulas (FLOPs), not measured as speed. Two sequential glances can be slower on a GPU than one large pass even when they need fewer FLOPs.
- The glance never missed here, so the experiment does not show what happens when the first look is wrong; in a fixed two-step model nothing can recover from that.
- Every training result comes from one run with fixed seeds on one laptop CPU.

## Files

| Path | What it is |
|---|---|
| `foveation_active_perception.py` | All 13 parts as one script (percent-format cells) |
| `foveation_active_perception.ipynb` | The same code as an executed notebook, with outputs |
| `results/foveation_active_perception_outputs.txt` | Printed output of every part |
| `results/*.png` | Plots from parts 4, 6, 12 and 13, and the four diagrams |
| `results/*.gif` | The six animations |
| `animations/*.py` | Manim scenes that render the animations, and two scripts that draw the Excalidraw diagrams |
| `animations/saccade_rollout_data.npz` | The 12 test runs saved by part 10, used by `animations/saccade_rollout.py` |
| `animations/*.mmd`, `animations/*.excalidraw` | Diagram sources |
| `requirements.txt` | Python packages |

## Run it

Tested with Python 3.11.9 on CPU. The full script takes about 5.5 minutes on a laptop.

```bash
pip install -r requirements.txt
python foveation_active_perception.py
```

Or open `foveation_active_perception.ipynb` in Jupyter and run all cells. Part 10 writes `animations/saccade_rollout_data.npz`.

To re-render an animation (needs Manim and a LaTeX installation):

```bash
manim render -qm animations/belief_update.py BeliefUpdate
```
