"""Infer the image task category from caption text to route the training config
(style-like vs subject-like) and the caption mode.

Six categories — person, style, logo, social, design, product — are inferred from
the dataset caption vocabulary, since the incoming request carries no category field.

Category -> training shape:
  - style, logo, social, design : STYLE-like — diverse subjects sharing a format/
    aesthetic. Use the style config (lower LR, AdamW).
  - person, product            : SUBJECT/consistency — one identity or one product
    across angles. Use the person config (Prodigy, identity-focused).
"""

import os
import re


# High-precision markers per task category, chosen to appear in the validator's
# synthetic logo/social/design/product prompts (image_synth_prompts.json) but NOT
# in ordinary person/style captions — so a normal photo/art prompt is not
# misclassified. Matched on WORD BOUNDARIES (so "ui" never matches "building",
# "cta" never matches a substring). A distinct-marker count >= threshold per
# category, counted across the whole dataset whose markers repeat image to image.
_CATEGORY_KEYWORDS = {
    "logo": [
        "logo", "logos", "logo mark", "lettermark", "wordmark", "monogram",
        "logotype", "brandmark", "brand mark", "emblem", "brand identity",
        "brand personality", "logo design", "logo collection", "vector logo",
        "vector mark", "typography direction", "icon mark",
    ],
    "social": [
        "social media", "social post", "social media post", "social media content",
        "instagram post", "instagram story", "campaign", "carousel", "story format",
        "call to action", "cta", "promotional graphic", "ad creative", "feed post",
        "announcement post", "headline", "subheadline",
    ],
    "design": [
        "ui", "ux", "ui design", "ux design", "user interface", "app screen",
        "mobile app", "mobile screen", "web app", "landing page", "app interface",
        "web dashboard", "dashboard screen", "ui collection", "interface screenshot",
        "wireframe", "navigation bar", "nav bar", "tab bar", "onboarding screen",
        "ui screenshot", "ui kit",
    ],
    "product": [
        "product photography", "product shot", "single product", "consistent product",
        "product trigger", "product variant", "isolated product", "product reference",
        "product mockup", "product render", "colorway", "packaging shot", "studio product",
    ],
}
# logo/social/design carry distinctive vocabulary -> need a clear signal; product
# captions read like ordinary object photos (only the repeated trigger truly marks
# them), so a misdetection safely falls back to 'person' (also a Prodigy subject path).
_CATEGORY_MIN_HITS = {"logo": 3, "social": 3, "design": 3, "product": 3}

# Categories that train with the STYLE config/template (diverse subjects, shared format).
# The remainder (person, product) train with the SUBJECT/person config.
_STYLE_LIKE_CATEGORIES = {"style", "logo", "social", "design"}

_KW_PATTERNS = {
    cat: [re.compile(rf"\b{re.escape(kw)}\b") for kw in kws]
    for cat, kws in _CATEGORY_KEYWORDS.items()
}

_IMAGE_EXTENSIONS = {".txt"}


def read_caption_prompts(train_data_dir: str) -> list[str]:
    """Read every caption .txt under train_data_dir (recursively)."""
    prompts: list[str] = []
    try:
        for root, _, files in os.walk(train_data_dir):
            for f in files:
                if f.endswith(".txt"):
                    try:
                        with open(os.path.join(root, f), "r", encoding="utf-8") as fh:
                            prompts.append(fh.read())
                    except Exception:
                        continue
    except Exception:
        pass
    return prompts


def detect_image_category(prompts: list[str], detected_styles) -> str:
    """Return one of person/style/logo/social/design/product from caption text.

    Order matters: a logo/social/design/product task often ALSO names a visual
    style (a logo can be 'minimalist', a UI 'flat'), so we score the distinctive
    category vocabulary FIRST and only fall back to the art-style short-circuit
    when no category clears its threshold. This keeps the per-category wedge firing
    on those tasks while leaving pure-style and person tasks unchanged (they hit no
    category markers -> styles? 'style' : 'person').
    """
    joined = " \n ".join(p.lower() for p in prompts if p)
    if not joined.strip():
        return "person"
    scores = {
        cat: sum(1 for pat in pats if pat.search(joined))
        for cat, pats in _KW_PATTERNS.items()
    }
    best_cat = max(scores, key=scores.get)
    if scores[best_cat] >= _CATEGORY_MIN_HITS.get(best_cat, 3):
        return best_cat
    if detected_styles:
        return "style"
    return "person"


def category_is_style(category: str) -> bool:
    """True if `category` should train with the STYLE config/template."""
    return (category or "").lower() in _STYLE_LIKE_CATEGORIES


def zayden_detect_trigger(prompts: list[str]) -> str | None:
    """Recover the trigger phrase from the dataset captions.

    The diversified image-synth pipeline embeds the same trigger at the start of
    every caption (a per-category trigger for logo/social/design/product, an
    instance token for person/product), but the validator does not currently
    forward that trigger to the trainer. We recover it from the caption text: the
    short leading comma-tag that repeats across a clear majority of the captions.
    Returns the trigger string (original casing) or None when none is consistent.
    """
    counts: dict[str, int] = {}
    originals: dict[str, str] = {}
    n = 0
    for p in prompts:
        if not p or not p.strip():
            continue
        n += 1
        lead = p.split(",")[0].strip()
        norm = lead.lower()
        # a trigger is a short token/name, not a full descriptive clause
        if not norm or len(norm.split()) > 4:
            continue
        counts[norm] = counts.get(norm, 0) + 1
        originals.setdefault(norm, lead)
    if n == 0 or not counts:
        return None
    best_norm, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count >= max(2, int(0.6 * n)):
        return originals[best_norm]
    return None
