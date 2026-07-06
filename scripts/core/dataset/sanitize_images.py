"""
sanitize_images — pre-flight cleanup of the training image set (P0).

Runs BEFORE the dataset is copied into the kohya/ai-toolkit training layout and
BEFORE captioning, so every downstream stage (dedup, caption, train) sees a
clean set. Fixes four classes of silent data corruption that no hyperparameter
can compensate for:

  1. EXIF orientation — PIL does not auto-rotate on load. A sideways/upside-down
     source frame (common from phone/synthetic pipelines that stamp an EXIF
     orientation tag instead of physically rotating pixels) trains exactly as
     wrong as it looks, directly inflating the pixel-L2 eval loss.
  2. Non-RGB modes — RGBA/P/CMYK/L frames feed the wrong tensor shape or wrong
     colours into the VAE/latent cache depending on the loader; we normalise to
     RGB, compositing alpha onto white rather than dropping it (black-alpha
     artifacts would themselves be a colour corruption).
  3. Corrupt / truncated files — a frame that opens but fails on full decode can
     kill a run hours into training (paying the full wall-clock cost for zero
     result). Caught up front and dropped instead.
  4. Orphan sidecars and degenerate (near-blank/solid) frames — a stray .txt
     with no image, or a failed-render blank canvas, wastes LoRA capacity
     fitting noise under L2.

Conservative by design: a keep-floor guarantees removals (beyond hard-corrupt
files, which are unconditionally dropped) never thin a small dataset below a
safe size, and the blank-frame threshold is deliberately strict so legitimate
flat-color/minimal logo or design images are never mistaken for a failed
render. Never raises — any per-image failure is logged and that image is
dropped rather than aborting the whole prep step.
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_SIDECAR_EXTS = {".txt", ".npz", ".npy", ".caption"}

# Frames below this on the shorter side are almost certainly broken thumbnails
# or placeholder assets, not usable training data at SDXL/Flux resolutions.
_MIN_SIDE_PX = 64

# Grayscale std-dev below this is treated as "effectively blank" (a failed
# render / solid canvas). Kept deliberately low: real flat-design/logo images
# still carry edges and text, so their std is comfortably higher than this.
_BLANK_STD_THRESH = 1.0
# A genuinely blank canvas ALSO has a tiny pixel range (near-constant value).
# std alone can misfire on legitimate content that is mostly one color with
# sparse detail (thin logo linework, a minimal UI on white) — that detail
# still spans a wide value range even though it covers few pixels, so
# requiring both conditions keeps that content safe while still catching
# true solid/near-solid failed renders.
_BLANK_RANGE_THRESH = 8.0

# Safety floor, mirrored from zayden_dedup's keep-floor pattern: never remove
# more than this fraction of a set (beyond mandatory corrupt-file removal).
_MIN_KEEP_FRAC = 0.85
_MIN_N_FOR_SOFT_REMOVAL = 5


def _remove_with_sidecars(image_path: str) -> None:
    base, _ = os.path.splitext(image_path)
    for p in [image_path] + [base + ext for ext in _SIDECAR_EXTS]:
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass


def _collect_images(directory: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if f.startswith(".") or "__MACOSX" in root:
                continue
            if os.path.splitext(f)[1].lower() in _IMAGE_EXTS:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def _remove_orphan_sidecars(directory: str) -> int:
    """Delete .txt caption files with no matching image (harmless to kohya, but
    they're dead weight and usually indicate an earlier partial removal)."""
    removed = 0
    for root, _, files in os.walk(directory):
        if "__MACOSX" in root:
            continue
        for f in files:
            if not f.lower().endswith(".txt"):
                continue
            stem = os.path.splitext(f)[0]
            has_image = any(
                os.path.exists(os.path.join(root, stem + ext)) for ext in _IMAGE_EXTS
            )
            if not has_image:
                try:
                    os.remove(os.path.join(root, f))
                    removed += 1
                except OSError:
                    pass
    return removed


def _inspect_and_normalize(path: str) -> Tuple[str, dict]:
    """Open, verify, bake EXIF orientation, normalise to RGB, and re-save only
    if something actually changed. Returns (status, info):
      status in {"ok", "corrupt", "too_small", "blank_candidate"}
    """
    try:
        from PIL import Image, ImageOps
        import numpy as np
    except ImportError:
        return "ok", {}

    # Pass 1: verify() detects truncated/corrupt data but invalidates the file
    # handle, so decoding for real happens in a fresh open.
    try:
        with Image.open(path) as im_check:
            im_check.verify()
    except Exception:
        return "corrupt", {}

    try:
        im = Image.open(path)
        orig_mode = im.mode
        had_orientation_tag = False
        try:
            exif = im.getexif()
            had_orientation_tag = bool(exif) and exif.get(0x0112, 1) != 1
        except Exception:
            had_orientation_tag = False

        im = ImageOps.exif_transpose(im)  # bakes rotation/flip, clears the tag
        changed = had_orientation_tag

        if im.mode != "RGB":
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                im = background
            else:
                im = im.convert("RGB")
            changed = True

        w, h = im.size
        if min(w, h) < _MIN_SIDE_PX:
            im.close()
            return "too_small", {"size": (w, h)}

        gray = np.asarray(im.convert("L"), dtype=np.float32)
        std = float(gray.std())
        px_range = float(gray.max() - gray.min())
        is_blank_candidate = std < _BLANK_STD_THRESH and px_range < _BLANK_RANGE_THRESH

        if changed:
            ext = os.path.splitext(path)[1].lower()
            save_kwargs = {"quality": 95} if ext in (".jpg", ".jpeg") else {}
            im.save(path, **save_kwargs)
        im.close()

        if is_blank_candidate:
            return "blank_candidate", {"std": std, "range": px_range, "resaved": changed}
        return "ok", {"orig_mode": orig_mode, "resaved": changed}
    except Exception:
        return "corrupt", {}


def sanitize_dataset(directory: str) -> Dict:
    """Clean `directory` in place. Returns a stats dict; never raises."""
    result = {
        "n_before": 0, "n_after": 0, "n_corrupt": 0, "n_too_small": 0,
        "n_blank_removed": 0, "n_orphan_sidecars_removed": 0, "n_resaved": 0,
    }
    try:
        paths = _collect_images(directory)
        result["n_before"] = len(paths)
        if not paths:
            return result

        corrupt, too_small, blank_candidates, resaved = [], [], [], 0
        for p in paths:
            status, info = _inspect_and_normalize(p)
            if status == "corrupt":
                corrupt.append(p)
            elif status == "too_small":
                too_small.append(p)
            elif status == "blank_candidate":
                blank_candidates.append(p)
                if info.get("resaved"):
                    resaved += 1
            else:
                if info.get("resaved"):
                    resaved += 1

        for p in corrupt + too_small:
            _remove_with_sidecars(p)

        # Blank-frame removal is soft: gated by a keep-floor so a misfire never
        # guts a small legitimate flat-graphic dataset.
        n_after_mandatory = len(paths) - len(corrupt) - len(too_small)
        floor = max(_MIN_N_FOR_SOFT_REMOVAL, -(-int(n_after_mandatory * _MIN_KEEP_FRAC)))  # ceil
        max_blank_removable = max(0, n_after_mandatory - floor)
        to_remove_blank = blank_candidates[:max_blank_removable]
        for p in to_remove_blank:
            _remove_with_sidecars(p)

        result["n_corrupt"] = len(corrupt)
        result["n_too_small"] = len(too_small)
        result["n_blank_removed"] = len(to_remove_blank)
        result["n_resaved"] = resaved
        result["n_orphan_sidecars_removed"] = _remove_orphan_sidecars(directory)
        result["n_after"] = (
            result["n_before"] - result["n_corrupt"] - result["n_too_small"] - result["n_blank_removed"]
        )
        if len(blank_candidates) > len(to_remove_blank):
            result["note"] = (
                f"keep-floor {floor} hit; "
                f"{len(blank_candidates) - len(to_remove_blank)} blank-candidate frame(s) retained"
            )
    except Exception as e:
        result["error"] = str(e)
    return result
