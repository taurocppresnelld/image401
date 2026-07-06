"""
zayden_dedup — perceptual near-duplicate removal for the training set (P0).

The synthetic image generator frequently emits near-identical variants of the
same concept. Under a fixed folder-level repeat, a duplicated image gets the
full Nx gradient weight of a distinct example, so the LoRA memorises that one
frame — exactly the overfitting the pixel-L2 metric punishes (round-2: a deeper
checkpoint scored 0.0866 vs a rival's 0.0735). Removing redundant copies before
training (and before the expensive caption pass) trades pointless re-exposure
for diverse coverage and reclaims caption/overhead time.

Pure-Python dHash (PIL + numpy, no extra dependency — the trainer image already
has both), union-find grouping at a CONSERVATIVE Hamming threshold so only truly
near-identical frames merge (two different logos for the same brand do NOT), and
a keep-floor so tiny sets are never thinned below a safe size.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_SIDECAR_EXTS = {".txt", ".npz", ".npy", ".caption"}


def _signature(path: str, hash_size: int = 8) -> Optional[Tuple[int, Tuple[float, ...]]]:
    """(dHash, colour) signature. dHash = 64-bit difference hash on grayscale
    (structure/edges). colour = mean RGB of a 2x2 downsample (8 numbers). Two
    images are near-duplicates only when BOTH match: structure (dHash) AND colour.
    This is essential for our flat-graphic domain — two logos with the SAME shape
    but DIFFERENT colours are NOT duplicates under pixel-L2, and a difference hash
    alone (near-zero on flat regions) would wrongly merge them."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return None
    try:
        # the FULL decode path is guarded: a truncated/corrupt frame can open but
        # fail on the lazy decode in np.asarray/resize. Returning None on ANY
        # failure makes that one image skipped, never crashing the whole dedup pass.
        im = Image.open(path).convert("RGB")
        g = np.asarray(im.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS), dtype=np.int16)
        diff = g[:, 1:] > g[:, :-1]
        bits = 0
        for b in diff.flatten().tolist():
            bits = (bits << 1) | (1 if b else 0)
        colour = tuple(np.asarray(im.resize((2, 2), Image.LANCZOS), dtype=np.float32).flatten().tolist())
        return bits, colour
    except Exception:
        return None


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _colour_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / max(1, len(a))   # mean abs per channel-cell


def _group_by(n: int, is_dup) -> List[List[int]]:
    """Union-find over a pairwise duplicate predicate. O(n^2) — fine for 10-50."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if is_dup(i, j):
                parent[find(i)] = find(j)
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [sorted(g) for g in groups.values()]


def near_dup_groups(hashes: List[int], max_hamming: int = 6) -> List[List[int]]:
    """Structure-only grouping (dHash Hamming). Kept for direct testing; the full
    pipeline also requires colour agreement (see dedup_dataset)."""
    return _group_by(len(hashes), lambda i, j: _hamming(hashes[i], hashes[j]) <= max_hamming)


def _collect_images(train_data_dir: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(train_data_dir):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in _IMAGE_EXTS:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def _remove_pair(image_path: str) -> None:
    """Delete an image and its caption/latent sidecars."""
    base, _ = os.path.splitext(image_path)
    for p in [image_path] + [base + ext for ext in _SIDECAR_EXTS]:
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass


def dedup_dataset(train_data_dir: str, max_hamming: int = 6, colour_thresh: float = 14.0,
                  min_n: int = 15, min_keep_frac: float = 0.6) -> Dict:
    """Remove near-duplicate images in place, keeping one representative per group.

    Two images merge only when their dHash agrees (structure) AND their colour
    signature agrees (so same-shape/different-colour flat graphics are kept).

    Gated for safety: a set smaller than `min_n` is left untouched (every image
    is precious there), and removals never thin the set below
    max(min_n, ceil(min_keep_frac * N)) — when a few huge dup clusters would
    breach that floor, only the most-redundant copies are dropped.

    Returns {n_before, n_after, n_removed, n_groups, dup_rate, representatives}.
    Deterministic: the lexicographically-first member of each group is kept.
    """
    paths = _collect_images(train_data_dir)
    n = len(paths)
    result = {"n_before": n, "n_after": n, "n_removed": 0, "n_groups": n, "dup_rate": 0.0}
    if n < min_n:
        result["note"] = f"N={n} < min_n={min_n}; dedup skipped"
        return result

    sigs: List[Tuple[str, int, Tuple[float, ...]]] = []
    for p in paths:
        sig = _signature(p)
        if sig is not None:
            sigs.append((p, sig[0], sig[1]))
    if len(sigs) < min_n:
        result["note"] = "too few hashable images; dedup skipped"
        return result

    hpaths = [p for p, _, _ in sigs]
    hashes = [h for _, h, _ in sigs]
    colours = [c for _, _, c in sigs]
    groups = _group_by(len(sigs), lambda i, j:
                       _hamming(hashes[i], hashes[j]) <= max_hamming
                       and _colour_dist(colours[i], colours[j]) <= colour_thresh)
    result["n_groups"] = len(groups)

    # candidate removals = every non-representative member of multi-image groups,
    # ordered so we drop from the LARGEST clusters first (the worst oversamplers).
    redundant: List[str] = []
    for g in sorted(groups, key=len, reverse=True):
        for idx in g[1:]:                       # keep g[0] (lexicographically first)
            redundant.append(hpaths[idx])

    floor = max(min_n, -(-int(len(sigs) * min_keep_frac)))   # ceil
    max_removable = max(0, len(sigs) - floor)
    to_remove = redundant[:max_removable]

    for p in to_remove:
        _remove_pair(p)

    result["n_removed"] = len(to_remove)
    result["n_after"] = n - len(to_remove)
    result["dup_rate"] = round(len(to_remove) / n, 4) if n else 0.0
    result["representatives"] = len(groups)
    if len(redundant) > len(to_remove):
        result["note"] = f"keep-floor {floor} hit; {len(redundant) - len(to_remove)} dupes retained"
    return result
