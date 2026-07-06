"""
Single-pass caption builder.

The training datasets are synthetic: each image ships with a rich source prompt in
its .txt file, and the validator's eval prompts derive from those source prompts.
So the source prompt is the highest-value caption signal. We keep it VERBATIM and,
only when there is room left under the text-encoder truncation window (75 tokens for
SDXL/CLIP, 220 for Flux/T5), append one short visual tail from a SINGLE VLM pass.
A long concatenated description (or a second BLIP-2 model) just pushes the source
prompt out of the window and drifts the learned prior away from the eval prompts.

Token accounting uses the ACTUAL text-encoder tokenizer (CLIP for SDXL, T5 for
Flux) when it can be loaded, falling back to a word-count heuristic only if the
tokenizer is unavailable. Every caption that gets written is hard-truncated to
`token_budget` with the real tokenizer as a final safety net, so a source prompt
can never be silently cut mid-token by the training-time truncation the old
heuristic-only version could walk into.
"""

import os
import gc
import traceback
from pathlib import Path


# Visual attributes a short tail should surface per category, used only when there
# is token budget left after the verbatim source prompt (or for the rare image that
# arrives with no source prompt at all).
_CATEGORY_TAIL_CUES = {
    "person": "expression, hair, clothing and colors, setting, lighting, shot framing",
    "style": "rendering style, dominant palette, texture and technique, lighting, mood",
    "logo": "mark type, exact brand text in quotes, typography, palette, layout, treatment",
    "social": "format, every visible headline and call-to-action in quotes, hierarchy, palette",
    "design": "screen purpose, visible labels and buttons in quotes, layout pattern, icons, palette",
    "product": "product type, materials and finish, colorway, signature details, angle, lighting, staging",
}
_FALLBACK_CATEGORY = "style"

# How many images to run through the VLM in a single forward pass. Batching
# trades a little peak VRAM for wall-clock: captioning eats into the task's
# hours_to_complete budget just like training does, so a slow serial pass can
# cost real training steps at the tail end of a run. Override with
# ZAYDEN_CAPTION_BATCH_SIZE if VRAM is tight.
_DEFAULT_BATCH_SIZE = 4


def _caption_mode(category: str | None = None) -> str:
    """Caption build strategy.
      inc      : one VLM rewrite per image that folds the source prompt in
                 organically (caption REPLACED). Real-eval showed this beats the
                 verbatim+tail build on STYLE content (dc5ef531 0.13906->0.13770,
                 fd1790a4 0.03534->0.03509), so it is the DEFAULT for the style
                 aesthetic category only.
      tail     : verbatim source + short budget-fitted VLM tail. DEFAULT for person
                 and the text-heavy categories (logo/social/design) and product,
                 where the source prompt (incl. the trigger and the validator's own
                 token distribution) must survive verbatim at the FRONT. On person
                 specifically, a full inc-rewrite drops that distribution and can
                 dilute the trigger -> it lost us the mann-e person task (rank 12);
                 all four repos that beat us there kept the source verbatim and only
                 APPENDED expression/clothing/setting detail. tail does exactly that.
      verbatim : source prompts untouched, no VLM.
    ZAYDEN_CAPTION_TAIL overrides: 0/off->verbatim, inc->inc, anything else->tail."""
    v = os.getenv("ZAYDEN_CAPTION_TAIL", "").strip().lower()
    if v in {"0", "false", "no", "off"}:
        return "verbatim"
    if v in {"inc", "incorporate", "rewrite"}:
        return "inc"
    if v in {"1", "tail", "true", "yes", "on"}:
        return "tail"
    # no override -> route by category. Only style takes the rewrite; person joins
    # the source-verbatim + appended-tail path (see docstring).
    cat = (category or "").lower().strip()
    return "inc" if cat == "style" else "tail"


def _tail_enabled(category=None) -> bool:
    return _caption_mode(category) != "verbatim"


_INC_FOCUS = {
    "person": "their emotion or expression, their clothing, and the background setting",
    "product": "the product's materials, finish and signature details, and the scene around it",
}
_INC_FOCUS_DEFAULT = ("the distinctive visual characteristics of this style — specific visual "
                      "elements, textures, colors, and techniques")


def _inc_prompt(category: str, original: str) -> str:
    focus = _INC_FOCUS.get((category or "").lower().strip(), _INC_FOCUS_DEFAULT)
    return (
        f'USER: <image>\nThe original caption is: "{original}". Study this image and write one '
        f"improved, highly detailed training caption grounded in what is visibly present. "
        f"Make sure to cover {focus}, and weave the original caption in naturally. "
        f"Reply with the caption text only.\nASSISTANT:"
    )


# --- token accounting: real tokenizer, heuristic fallback -------------------

_TOKENIZER_IDS = {
    "clip": "openai/clip-vit-large-patch14",
    "t5": "google/t5-v1_1-xxl",
    # Krea 2, Qwen-Image, and Z-Image all condition on a Qwen3-VL text encoder.
    # There's no separately-published tokenizer id for the VL variant, but its
    # BPE vocab/merges are shared with the base Qwen3 line, which is a close
    # enough proxy for token COUNTING purposes -- the hard truncation safety
    # net in _truncate_to_budget means an approximate count only risks being
    # off by a token or two at the boundary, never an unbounded caption.
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
}
_TOKENIZER_CACHE: dict = {}


def _tokenizer_kind(token_budget: int) -> str:
    """Pick the tokenizer family purely off the budget the caller already
    computes from model_type, so no extra parameter threading is required at
    call sites. Three bands: SDXL/CLIP (75), Flux/T5 (220), Qwen3-VL family
    (currently 512 by default -- see ZAYDEN_QWEN_CAPTION_BUDGET in image_trainer.py)."""
    if token_budget >= 400:
        return "qwen"
    if token_budget >= 150:
        return "t5"
    return "clip"


def _get_tokenizer(kind: str):
    """Lazy-load and cache the real text-encoder tokenizer. Returns None (and
    logs once) if it can't be loaded, so callers fall back to the heuristic
    counter instead of failing captioning altogether."""
    if kind in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[kind]
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(_TOKENIZER_IDS[kind])
    except Exception as e:
        print(f"[caption] {kind} tokenizer unavailable ({e}); using word-count estimate.", flush=True)
        tok = None
    _TOKENIZER_CACHE[kind] = tok
    return tok


def _est_tokens_fallback(text: str) -> int:
    """Conservative CLIP/T5 sub-word count proxy, used only when the real
    tokenizer can't be loaded (offline env, no network for the small tokenizer
    files, etc)."""
    if not text:
        return 0
    return round(len(text.split()) * 1.35) + text.count(",")


def _count_tokens(text: str, kind: str) -> int:
    if not text:
        return 0
    tok = _get_tokenizer(kind)
    if tok is None:
        return _est_tokens_fallback(text)
    try:
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        return _est_tokens_fallback(text)


def _truncate_to_budget(text: str, budget: int, kind: str) -> str:
    """Hard safety net applied to every caption right before it's written.
    Guarantees the on-disk caption never exceeds the text encoder's real
    truncation window, so if it IS cut, it's cut here — deterministically, with
    the trigger/source prompt already at the front protected — rather than
    unpredictably by the tokenizer at train time."""
    if not text or budget <= 0:
        return text
    tok = _get_tokenizer(kind)
    if tok is None:
        words = text.split()
        while words and _est_tokens_fallback(" ".join(words)) > budget:
            words.pop()
        return " ".join(words) if words else text[:1]
    try:
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) <= budget:
            return text
        out = tok.decode(ids[:budget], skip_special_tokens=True)
        return out.strip(" ,;.") or text
    except Exception:
        return text


def _resolve_cue(category: str) -> str:
    return _CATEGORY_TAIL_CUES.get((category or "").lower().strip(),
                                   _CATEGORY_TAIL_CUES[_FALLBACK_CATEGORY])


def _tail_prompt(category: str, original: str, tail_words: int) -> str:
    return (
        f'USER: <image>\nThis image already has the caption: "{original}". '
        f"In at most {tail_words} words, add ONLY concrete visual details that are clearly "
        f"present but missing from that caption ({_resolve_cue(category)}). "
        f"Reply with a short comma-separated tag phrase only — no restatement, no preamble.\nASSISTANT:"
    )


def _full_prompt(category: str, word_budget: int) -> str:
    return (
        f"USER: <image>\nWrite one dense training caption describing only what is visibly "
        f"present in this image ({_resolve_cue(category)}). At most {word_budget} words, "
        f"comma-separated, no preamble.\nASSISTANT:"
    )


def auto_caption_dataset(dataset_dir: str, category: str = "style",
                         trigger_word: str | None = None, token_budget: int = 75):
    """Keep each source prompt verbatim; append a short budget-fitted tail only when
    there is room. `token_budget` is the text-encoder truncation window (75 SDXL, 220 Flux).
    Set ZAYDEN_CAPTION_TAIL=0 to keep source prompts verbatim with no VLM tail."""
    kind = _tokenizer_kind(token_budget)
    print(f"--- Caption build (single-pass, budget={token_budget}, category={category}, "
          f"trigger={trigger_word or 'none'}, mode={_caption_mode(category)}, "
          f"tokenizer={kind}) for {dataset_dir} ---", flush=True)

    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    images = []
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            p = Path(os.path.join(root, f))
            if p.suffix.lower() in image_extensions:
                images.append(p)
    if not images:
        print("No images found; skipping captioning.", flush=True)
        return
    print(f"Found {len(images)} images to caption.", flush=True)

    def _read_original(p):
        t = p.with_suffix('.txt')
        if t.exists():
            try:
                return open(t, encoding="utf-8").read().strip()
            except Exception:
                return ""
        return ""

    def _apply_trigger(cap):
        if trigger_word:
            tw = trigger_word.strip()
            if tw and tw.lower() not in (cap or "").lower():
                return f"{tw}, {cap}" if cap else tw
        return cap

    def _finalize_and_write(p, cap):
        """Apply the trigger (kept safe at the front) then hard-truncate to the
        real token budget before writing — the single choke point every path
        (verbatim, tail, inc, full, and every failure fallback) goes through."""
        final = _truncate_to_budget(_apply_trigger(cap), token_budget, kind)
        with open(p.with_suffix('.txt'), "w", encoding="utf-8") as fh:
            fh.write(final)

    # Decide per image: keep the source prompt verbatim, append a tail when there is
    # budget room, rewrite-with-incorporation, or generate fresh when no source.
    # Uses the real tokenizer count (falls back to the heuristic only if it can't
    # load) so the room-left estimate that drives tail_words is accurate.
    cmode = _caption_mode(category)
    plan = []  # (path, original, mode, tail_words)
    for p in images:
        original = _read_original(p)
        ot = _count_tokens(original, kind)
        if cmode == "verbatim":
            plan.append((p, original, "verbatim", 0))
        elif not original:
            plan.append((p, original, "full", max(8, round(token_budget / 1.6))))
        elif cmode == "inc":
            plan.append((p, original, "inc", 0))
        elif ot < token_budget - 12:
            room = token_budget - ot - 4
            tail_max = max(0, min(64, round(48 * (1 - min(ot / token_budget, 1)))))
            tail_words = max(0, round(min(room, tail_max) / 1.35))
            plan.append((p, original, "tail" if tail_words >= 3 else "verbatim", tail_words))
        else:
            plan.append((p, original, "verbatim", 0))

    if not any(m in ("tail", "full", "inc") for _, _, m, _ in plan):
        for p, original, _, _ in plan:
            _finalize_and_write(p, original)
        print("All source prompts fill the budget; kept verbatim (no VLM pass).", flush=True)
        return

    try:
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        from PIL import Image
        import torch
    except ImportError as e:
        print(f"VLM deps missing ({e}); writing source prompts verbatim.", flush=True)
        for p, original, _, _ in plan:
            _finalize_and_write(p, original)
        return

    local_dir = "/opt/models/llava"
    batch_size = max(1, int(os.getenv("ZAYDEN_CAPTION_BATCH_SIZE", str(_DEFAULT_BATCH_SIZE))))
    model = None
    processor = None
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading LLaVA v1.5 7B from {local_dir}...", flush=True)
        processor = AutoProcessor.from_pretrained(local_dir, use_fast=False)
        model = LlavaForConditionalGeneration.from_pretrained(
            local_dir, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        model.eval()
        # Batched generation needs a pad token and left padding (decoder-style
        # generate() expects the batch's real content flush against the end).
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.padding_side = "left"

        # verbatim entries need no VLM call; write them immediately and only
        # batch the remainder.
        vlm_items = []
        for p, original, mode, tail_words in plan:
            if mode == "verbatim":
                _finalize_and_write(p, original)
            else:
                vlm_items.append((p, original, mode, tail_words))

        for start in range(0, len(vlm_items), batch_size):
            batch = vlm_items[start:start + batch_size]
            entries, prompts, pil_images, max_news = [], [], [], []
            for p, original, mode, tail_words in batch:
                try:
                    pil_images.append(Image.open(p).convert("RGB"))
                except Exception as e:
                    print(f"Caption failed for {p.name}: {e}; keeping source prompt.", flush=True)
                    _finalize_and_write(p, original)
                    continue
                if mode == "inc":
                    prompts.append(_inc_prompt(category, original))
                    max_news.append(300)
                elif mode == "full":
                    prompts.append(_full_prompt(category, tail_words))
                    max_news.append(max(16, tail_words * 2 + 8))
                else:
                    prompts.append(_tail_prompt(category, original, tail_words))
                    max_news.append(max(16, tail_words * 2 + 8))
                entries.append((p, original, mode, tail_words))

            if not entries:
                continue

            try:
                inputs = processor(text=prompts, images=pil_images, return_tensors="pt",
                                   padding=True).to(device, dtype)
                with torch.no_grad():
                    out_ids = model.generate(**inputs, max_new_tokens=max(max_news))
                outs = processor.batch_decode(out_ids, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)
            except Exception as e:
                print(f"Batch caption failed ({e}); keeping source prompts for this batch.", flush=True)
                for p, original, _, _ in entries:
                    _finalize_and_write(p, original)
                continue

            for (p, original, mode, tail_words), out in zip(entries, outs):
                try:
                    piece = " ".join(out.split("ASSISTANT:")[-1].split())
                    if mode == "tail" and tail_words > 0:
                        piece = " ".join(piece.split()[:tail_words]).strip(" ,;.")
                    if mode in ("full", "inc"):
                        final = piece or original
                    else:
                        final = f"{original}, {piece}" if piece else original
                    _finalize_and_write(p, final)
                except Exception as e:
                    print(f"Caption post-process failed for {p.name}: {e}; keeping source prompt.", flush=True)
                    _finalize_and_write(p, original)
    except Exception as e:
        print(f"VLM load/run error: {e}; writing source prompts verbatim.", flush=True)
        traceback.print_exc()
        for p, original, _, _ in plan:
            _finalize_and_write(p, original)
    finally:
        try:
            del model, processor
        except (NameError, UnboundLocalError):
            pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("--- Caption build complete ---", flush=True)
