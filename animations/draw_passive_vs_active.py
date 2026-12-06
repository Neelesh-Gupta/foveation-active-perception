"""Generate passive-vs-active.excalidraw next to this script (passive vs active perception)."""
import json
from pathlib import Path

elements: list[dict] = []
_seed = 5000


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


def ellipse(x, y, w, h, **kw):
    return _base("ellipse", x, y, w, h, **kw)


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


def box(label: str, cx: float, y: float, w: float, h: float, fill: str, size: int = 18):
    rect(cx - w / 2, y, w, h, fill=fill)
    text(label, cx, y + (h - size * 1.25 * len(label.split("\n"))) / 2, size=size, centre=True)


GREEN, RED, GREY, TITLE = "#15803d", "#c92a2a", "#6b7280", "#1e40af"

# ---- left: passive perception
cx = 300
text("Passive perception", cx, 20, size=26, color=TITLE, centre=True)
rect(cx - 60, 90, 120, 70, fill="#e5dbff")
ellipse(cx - 18, 104, 36, 36, fill="#ffffff")
text("camera", cx + 70, 112, size=17)
arrow(cx, 165, [[0, 0], [0, 45]])
text("every pixel,\nevery time", cx + 18, 168, size=16, color=GREY)
rect(cx - 80, 220, 160, 120, fill="#f1f3f5", round=False)
for k in range(1, 4):
    arrow_free = _base("line", cx - 80 + k * 40, 220, 0, 120, stroke="#adb5bd", sw=1)
    arrow_free.update({"points": [[0, 0], [0, 120]], "lastCommittedPoint": None, "startBinding": None,
                       "endBinding": None, "startArrowhead": None, "endArrowhead": None, "roundness": None})
    line_h = _base("line", cx - 80, 220 + k * 30, 160, 0, stroke="#adb5bd", sw=1)
    line_h.update({"points": [[0, 0], [160, 0]], "lastCommittedPoint": None, "startBinding": None,
                   "endBinding": None, "startArrowhead": None, "endArrowhead": None, "roundness": None})
text("full image", cx, 346, size=17, centre=True)
arrow(cx, 375, [[0, 0], [0, 35]])
box("model", cx, 415, 140, 55, "#d0bfff")
arrow(cx, 475, [[0, 0], [0, 35]])
box("answer Y", cx, 515, 140, 55, "#b2f2bb")
text("data fixed in advance: p(O | Y)", cx, 600, size=18, color=GREY, centre=True)
text("+ one simple pass", cx - 150, 640, size=18, color=GREEN)
text("- pays for every pixel", cx - 150, 675, size=18, color=RED)

# ---- right: active perception loop
cx = 900
text("Active perception", cx - 60, 20, size=26, color=TITLE, centre=True)
box("belief b_t(y)", cx - 60, 105, 180, 60, "#c3fae8")
box("choose\naction g_t", cx + 140, 280, 160, 70, "#ffd8a8")
box("look:\nO_t ~ p(O | Y, g_t)", cx - 60, 455, 210, 70, "#a5d8ff")
box("Bayes\nupdate", cx - 250, 280, 140, 70, "#e5dbff")
arrow(cx + 30, 165, [[0, 0], [100, 110]])                 # belief -> choose action
arrow(cx + 140, 355, [[0, 0], [-80, 95]])                 # choose action -> look
arrow(cx - 170, 490, [[0, 0], [-75, -135]])               # look -> Bayes update
arrow(cx - 250, 275, [[0, 0], [90, -115]])                # Bayes update -> belief
box("answer Y", cx + 180, 95, 120, 50, "#b2f2bb")
arrow(cx + 30, 120, [[0, 0], [88, 0]], style="dashed")
text("stop when confident\nor budget T used", cx + 180, 152, size=16, color=GREY, centre=True)
text("the observer chooses what data it gets", cx - 40, 600, size=18, color=GREY, centre=True)
text("+ looks only where it helps", cx - 190, 640, size=18, color=GREEN)
text("- sequential, needs a good policy", cx - 190, 675, size=18, color=RED)

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": elements,
       "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"}, "files": {}}
out = Path(__file__).with_name("passive-vs-active.excalidraw")
out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
print(f"wrote {out.name}: {len(elements)} elements")
