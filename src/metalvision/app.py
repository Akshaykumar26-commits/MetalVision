"""MetalVision offline demo (issue #18).

Desktop app (Tkinter, no internet needed) with two tools:
  1. Defect classifier: NEU-DET hot-rolled steel surface defects (ONNX MobileNetV2, CPU)
  2. Grain-size analyser: CLAHE + Otsu + ASTM E112 linear-intercept

Run from source:   python -m metalvision.app
Command line:      MetalVision.exe --selftest | --classify IMAGE | --grain IMAGE --scale UM_PER_PX
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from metalvision import __version__, grain, infer

DEFECT_NOTE = (
    "Trained only on NEU-DET images (200x200 greyscale hot-rolled steel strip, 6 defect types). "
    "On other kinds of images the answer is not meaningful. Confidence below 70% is flagged as uncertain."
)
GRAIN_NOTE = (
    "Method: CLAHE + Otsu threshold + ASTM E112 linear intercept. Needs the image scale (um per pixel, "
    "from the scale bar). So far checked on a synthetic grid only; comparison with ImageJ on real "
    "micrographs is still pending, so treat the numbers as indicative."
)


def png_photo(bgr: np.ndarray, max_side: int) -> tk.PhotoImage:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale != 1:
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("could not encode image for display")
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()))


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"MetalVision {__version__}: steel inspection demo")
        self.geometry("1020x700")
        self.minsize(900, 640)
        self.clf = infer.OnnxDefectClassifier()
        self._photos: dict[str, tk.PhotoImage] = {}

        meta = self.clf.meta
        header = ttk.Label(
            self,
            text=f"Model: {meta['model']}  |  held-out test accuracy of this model {meta['test_accuracy_this_run'] * 100:.1f}% "
            f"({meta['n_test']} images, one run; 3-run mean 99.6%)",
            padding=8,
            wraplength=980,
            justify="left",
        )
        header.pack(fill="x")
        # Re-wrap the header when the window is resized so it is never cut off.
        self.bind("<Configure>", lambda e: header.configure(wraplength=max(300, self.winfo_width() - 24)) if e.widget is self else None)
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=8, pady=4)
        self._build_defect_tab(tabs)
        self._build_grain_tab(tabs)

    # ------------------------------------------------------------------ defect tab
    def _build_defect_tab(self, tabs: ttk.Notebook) -> None:
        tab = ttk.Frame(tabs, padding=10)
        tabs.add(tab, text="Defect classifier")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        ttk.Button(left, text="Open image...", command=self.open_defect_image).pack(anchor="w")
        self.defect_img = ttk.Label(left)
        self.defect_img.pack(pady=10)
        self.defect_path = ttk.Label(left, text="No image loaded", wraplength=420)
        self.defect_path.pack(anchor="w")

        right = ttk.Frame(tab, padding=(20, 0))
        right.pack(side="left", fill="both", expand=True)
        self.defect_result = ttk.Label(right, text="Prediction: -", font=("Segoe UI", 16, "bold"))
        self.defect_result.pack(anchor="w")
        self.defect_flag = ttk.Label(right, text="", foreground="#b45309")
        self.defect_flag.pack(anchor="w", pady=(0, 10))
        self.bars: dict[str, tuple[ttk.Progressbar, ttk.Label]] = {}
        for cls in self.clf.classes:
            row = ttk.Frame(right)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=cls, width=16).pack(side="left")
            bar = ttk.Progressbar(row, maximum=100, length=300)
            bar.pack(side="left", padx=6)
            val = ttk.Label(row, text="", width=8)
            val.pack(side="left")
            self.bars[cls] = (bar, val)
        ttk.Label(right, text=DEFECT_NOTE, wraplength=430, foreground="#555").pack(anchor="w", pady=16)

    def open_defect_image(self) -> None:
        path = filedialog.askopenfilename(title="Choose a steel surface image", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            gray = infer.read_gray(path)
            result = self.clf.predict(gray)
        except Exception as exc:  # show any problem to the user instead of crashing the window
            messagebox.showerror("MetalVision", str(exc))
            return
        self._photos["defect"] = png_photo(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 400)
        self.defect_img.configure(image=self._photos["defect"])
        self.defect_path.configure(text=Path(path).name)
        self.defect_result.configure(text=f"Prediction: {result['label']}  ({result['confidence'] * 100:.1f}%)")
        self.defect_flag.configure(text="Uncertain: confidence is below 70%" if result["uncertain"] else "")
        for cls, (bar, val) in self.bars.items():
            p = result["probs"][cls] * 100
            bar["value"] = p
            val.configure(text=f"{p:.1f}%")

    # ------------------------------------------------------------------ grain tab
    def _build_grain_tab(self, tabs: ttk.Notebook) -> None:
        tab = ttk.Frame(tabs, padding=10)
        tabs.add(tab, text="Grain-size analyser")
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(top, text="Open micrograph...", command=self.open_micrograph).pack(side="left")
        ttk.Button(top, text="Use synthetic example", command=self.use_synthetic).pack(side="left", padx=6)
        ttk.Label(top, text="Scale (um per pixel):").pack(side="left", padx=(20, 4))
        self.scale_var = tk.StringVar(value="1.0")
        ttk.Entry(top, textvariable=self.scale_var, width=8).pack(side="left")
        self.clahe_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="CLAHE", variable=self.clahe_var).pack(side="left", padx=10)
        ttk.Button(top, text="Analyse", command=self.run_grain).pack(side="left")

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=10)
        self.grain_img = ttk.Label(body)
        self.grain_img.pack(side="left", padx=(0, 20))
        side = ttk.Frame(body)
        side.pack(side="left", fill="both", expand=True)
        self.grain_result = ttk.Label(side, text="Load an image, set the scale, press Analyse.", font=("Segoe UI", 12), justify="left", wraplength=380)
        self.grain_result.pack(anchor="w")
        ttk.Label(side, text=GRAIN_NOTE, wraplength=380, foreground="#555").pack(anchor="w", pady=16)
        self.current_gray: np.ndarray | None = None

    def open_micrograph(self) -> None:
        path = filedialog.askopenfilename(title="Choose a micrograph", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.current_gray = infer.read_gray(path)
        except Exception as exc:
            messagebox.showerror("MetalVision", str(exc))
            return
        self._show_grain(grain.overlay(self.current_gray, np.zeros_like(self.current_gray)))
        self.grain_result.configure(text=f"Loaded {Path(path).name} ({self.current_gray.shape[1]}x{self.current_gray.shape[0]} px). Set the scale and press Analyse.")

    def use_synthetic(self) -> None:
        self.current_gray = grain.make_synthetic_grid()
        self.scale_var.set("1.0")
        self._show_grain(grain.overlay(self.current_gray, np.zeros_like(self.current_gray)))
        self.grain_result.configure(text="Synthetic grid: boundaries every 40 px, so with 1 um/px the true mean intercept is 40 um (ASTM G = 5.99). Press Analyse.")

    def _show_grain(self, bgr: np.ndarray) -> None:
        self._photos["grain"] = png_photo(bgr, 480)
        self.grain_img.configure(image=self._photos["grain"])

    def run_grain(self) -> None:
        if self.current_gray is None:
            messagebox.showinfo("MetalVision", "Open a micrograph first (or use the synthetic example).")
            return
        try:
            scale = float(self.scale_var.get().replace(",", "."))
            res = grain.analyze(self.current_gray, scale, use_clahe=self.clahe_var.get())
        except ValueError as exc:
            messagebox.showerror("MetalVision", str(exc))
            return
        self._show_grain(grain.overlay(self.current_gray, res["mask"]))
        self.grain_result.configure(
            text=f"Mean intercept length: {res['mean_intercept_um']:.2f} um\n"
            f"ASTM E112 grain size number G: {res['astm_g']:.2f}\n"
            f"Boundary crossings counted: {res['n_intercepts']}\n"
            f"Red = detected boundaries ({res['boundary_fraction'] * 100:.1f}% of pixels)"
        )


# ------------------------------------------------------------------------- command line
def selftest() -> dict:
    """Headless check that the bundled model, the libraries and the maths all work."""
    clf = infer.OnnxDefectClassifier()
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (200, 200), dtype=np.uint8)
    pred = clf.predict(noise)
    total = sum(pred["probs"].values())
    g = grain.analyze(grain.make_synthetic_grid(), 1.0)
    checks = {
        "probabilities_sum_to_one": abs(total - 1.0) < 1e-5,
        "six_classes": len(pred["probs"]) == 6,
        "grain_G_in_expected_range": 5.5 < g["astm_g"] < 6.0,
        "mean_intercept_um_in_expected_range": 40 < g["mean_intercept_um"] < 47,
    }
    return {
        "version": __version__,
        "frozen_exe": bool(getattr(sys, "frozen", False)),
        "model": clf.meta["model"],
        "predicted_on_noise": pred["label"],
        "grain_G_synthetic": round(g["astm_g"], 3),
        "grain_mean_intercept_um_synthetic": round(g["mean_intercept_um"], 2),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="MetalVision")
    p.add_argument("--selftest", action="store_true", help="run a headless self-check and exit")
    p.add_argument("--out", type=Path, help="file for the JSON result of --selftest / --classify / --grain")
    p.add_argument("--classify", type=Path, help="classify one image and print JSON")
    p.add_argument("--grain", type=Path, help="analyse one micrograph and print JSON")
    p.add_argument("--scale", type=float, default=1.0, help="um per pixel for --grain")
    args = p.parse_args(argv)

    if args.selftest:
        result = selftest()
        out = args.out or Path("selftest_result.json")
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if sys.stdout:
            print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    if args.classify or args.grain:
        if args.classify:
            payload = infer.OnnxDefectClassifier().predict(infer.read_gray(args.classify))
        else:
            r = grain.analyze(infer.read_gray(args.grain), args.scale)
            payload = {k: v for k, v in r.items() if k != "mask"}
        text = json.dumps(payload, indent=2)
        if args.out:  # the windowed .exe has no console, so a file is the reliable way to read results
            args.out.write_text(text, encoding="utf-8")
        if sys.stdout:
            print(text)
        return 0
    App().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
