"""Take two screenshots of the demo window for the documentation (issue #22).

Opens the app, loads a held-out test image / the synthetic grain example, and grabs the
window area from the screen. Needs a visible Windows desktop and Pillow.

Run:  python scripts/make_app_screenshots.py
Writes docs/figures/app_defect.png and docs/figures/app_grain.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from tkinter import filedialog

from PIL import ImageGrab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metalvision import app, split  # noqa: E402

OUT = ROOT / "docs" / "figures"


def grab(win: app.App, name: str) -> None:
    win.lift()
    win.attributes("-topmost", True)
    for _ in range(30):
        win.update()
    x, y, w, h = win.winfo_rootx(), win.winfo_rooty(), win.winfo_width(), win.winfo_height()
    m = 10  # trim the window border so no desktop pixels leak into the picture
    ImageGrab.grab(bbox=(x + m, y, x + w - m, y + h - m)).save(OUT / name)
    print("saved", name, (w, h))


def main() -> None:
    # Windows display scaling: make Tk report physical pixels so the screen grab matches the window.
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    sp = split.load_split(ROOT / "splits" / "neu_seed42.json")
    sample = next(p for p, c in split.split_paths(sp, "test") if c == "scratches" and p.name == "scratches_106.jpg")

    win = app.App()
    win.geometry("1020x700+40+40")
    filedialog.askopenfilename = lambda **kw: str(sample)
    win.open_defect_image()
    grab(win, "app_defect.png")

    win.use_synthetic()
    win.run_grain()
    # switch to the grain tab
    for child in win.winfo_children():
        if child.winfo_class() == "TNotebook":
            child.select(1)
    grab(win, "app_grain.png")
    win.destroy()


if __name__ == "__main__":
    main()
