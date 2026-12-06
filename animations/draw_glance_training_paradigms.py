"""Generate glance-training-paradigms.excalidraw next to this script (three ways to learn where to look)."""
import json
from pathlib import Path

elements: list[dict] = []
_seed = 1000


def _base(kind: str, x: float, y: float, w: float, h: float, **kw) -> dict:
    global _seed
    _seed += 1
    el = {
        "id": f"{kind}-{_seed}", "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
        "strokeColor": kw.get("stroke", "#1e1e1e"), "backgroundColor": kw.get("fill", "transparent"),
        "fillStyle": "solid", "strokeWidth": kw.get("sw", 2), "strokeStyle": kw.get("style", "solid"),
        "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 3} if kind == "rectangle" and kw.get("round", True) else None,
        "seed": _seed, "version": 1, "versionNonce": _seed * 7, "isDeleted": False,
        "boundElements": None, "updated": 1, "link": None, "locked": False,
    }
    elements.append(el)
    return el


def rect(x, y, w, h, **kw):
    return _base("rectangle", x, y, w, h, **kw)


def text(s: str, x: float, y: float, size: int = 18, color: str = "#374151", centre: bool = False):
    lines = s.split("\n")
    w = max(len(line) for line in lines) * size * 0.5
    h = len(lines) * size * 1.25
    if centre:
        x -= w / 2
    el = _base("text", x, y, w, h, stroke=color)
    el.update({"text": s, "fontSize": size, "fontFamily": 5, "textAlign": "center" if centre else "left",
               "verticalAlign": "top", "containerId": None, "originalText": s, "autoResize": True,
               "lineHeight": 1.25, "roundness": None})
    return el


def arrow(x0, y0, pts, color="#3b82f6", style="solid", sw=2):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    el = _base("arrow", x0, y0, max(xs) - min(xs), max(ys) - min(ys), stroke=color, style=style, sw=sw)
    el.update({"points": pts, "lastCommittedPoint": None, "startBinding": None, "endBinding": None,
               "startArrowhead": None, "endArrowhead": "arrow", "roundness": {"type": 2}})
    return el


CANVAS_W, CANVAS_H = 240, 160
COLS = [210, 600, 990]
GREEN, RED = "#15803d", "#c92a2a"


def canvas_sketch(cx: float, top: float):
    """The needle canvas: dark frame, a few clutter specks, the digit near the top-right corner."""
    x0 = cx - CANVAS_W / 2
    rect(x0, top, CANVAS_W, CANVAS_H, fill="#f1f3f5", round=False)
    for dx, dy in [(30, 40), (90, 120), (150, 70), (60, 95)]:
        rect(x0 + dx, top + dy, 10, 10, fill="#adb5bd", stroke="#adb5bd", sw=1, round=False)
    rect(x0 + 185, top + 18, 30, 38, fill="#a5d8ff", stroke="#1971c2", round=False)
    text("7", x0 + 194, top + 22, size=22, color="#1e40af")
    return x0


text("Three ways to learn where to look", 600, 24, size=28, color="#1e40af", centre=True)

# ---- column 1: soft glimpse (STN)
cx = COLS[0]
text("Soft glimpse (STN)", cx, 84, size=22, color="#1e40af", centre=True)
x0 = canvas_sketch(cx, 130)
gx, gy = x0 + 70, 130 + 45
rect(gx, gy, 70, 70, stroke="#f59e0b", style="dashed", sw=3, round=False)
for px, py, dx, dy in [(gx, gy + 35, -22, 0), (gx + 70, gy + 35, 22, 0), (gx + 35, gy, 0, -22), (gx + 35, gy + 70, 0, 22)]:
    arrow(px, py, [[0, 0], [dx, dy]], color="#f59e0b", sw=2)
text("gradients come only from\npixels next to the glimpse", cx, 320, size=17, centre=True)
text("+ differentiable:\n   plain backprop", x0 - 10, 560, size=18, color=GREEN)
text("- no signal about a\n   far-away target", x0 - 10, 630, size=18, color=RED)

# ---- column 2: hard crop + REINFORCE
cx = COLS[1]
text("Hard crop + REINFORCE", cx, 84, size=22, color="#1e40af", centre=True)
x0 = canvas_sketch(cx, 130)
rect(x0 + 170, 130 + 8, 60, 58, stroke="#c92a2a", sw=3, round=False)
text("sample g ~ policy", x0 + 8, 130 + 8, size=16, color="#374151")
rect(cx - 95, 340, 190, 60, fill="#d0bfff")
text("reader -> reward R", cx, 357, size=18, centre=True)
arrow(x0 + 200, 130 + 66, [[0, 0], [-10, 140]], color="#3b82f6")
rect(cx - 205, 455, 100, 50, fill="#a5d8ff")
text("policy", cx - 155, 467, size=18, centre=True)
arrow(cx - 95, 400, [[0, 0], [-55, 55]], color="#3b82f6")
text("update by\nR x grad log pi(g)", cx + 40, 450, size=17, color="#374151", centre=True)
arrow(cx - 185, 455, [[0, 0], [-12, -100], [58, -160]], color="#3b82f6", style="dashed")   # policy picks g on the canvas
text("sample g", cx - 268, 360, size=16, color="#374151")
text("+ only the crop is processed:\n   real compute savings", x0 - 40, 560, size=18, color=GREEN)
text("- high-variance gradients,\n   slower learning", x0 - 40, 630, size=18, color=RED)

# ---- column 3: VLM + crop tool
cx = COLS[2]
text("VLM + crop tool", cx, 84, size=22, color="#1e40af", centre=True)
rect(cx - 130, 130, 110, 60, fill="#d0bfff")
text("VLM", cx - 75, 147, size=22, centre=True)
rect(cx - 5, 125, 145, 70, fill="#fff3bf")
text('"zoom\n[x1, y1, x2, y2]"', cx + 67, 133, size=17, centre=True)
x0 = cx - CANVAS_W / 2
rect(x0 + 40, 230, 160, 100, fill="#f1f3f5", round=False)
rect(x0 + 145, 240, 40, 40, stroke="#c92a2a", sw=3, round=False)
text("high-res crop", cx - 30, 335, size=16, centre=True)
arrow(cx + 67, 195, [[0, 0], [-20, 40]], color="#3b82f6")
for k in range(6):
    rect(x0 + 10 + k * 34, 400, 28, 28, fill="#c3fae8" if k < 5 else "#ffc9c9", round=False)
text("context: text tokens + crop tokens", cx, 440, size=16, centre=True)
arrow(x0 + 185, 332, [[0, 0], [9, 64]], color="#3b82f6")
arrow(x0 + 5, 414, [[0, 0], [-25, -40], [5, -220]], color="#3b82f6", style="dashed")
text("RL reward = correct answer", cx, 500, size=17, color="#374151", centre=True)
text("+ the model's reasoning\n   decides where to look", x0 - 10, 560, size=18, color=GREEN)
text("- every zoom is another\n   sequential model call", x0 - 10, 630, size=18, color=RED)

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": elements,
       "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"}, "files": {}}
out = Path(__file__).with_name("glance-training-paradigms.excalidraw")
out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
print(f"wrote {out.name}: {len(elements)} elements")
