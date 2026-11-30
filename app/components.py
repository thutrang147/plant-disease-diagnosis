"""Accessible presentation helpers for the research demo."""

import html
import re
from collections import Counter

ARCH_COLORS = {
    "light": {"resnet18": "#257de0", "vit": "#c55b13"},
    "dark": {"resnet18": "#65aaff", "vit": "#ffab6a"},
}

CSS = """
<style>
.pd-eyebrow {font-family:ui-monospace,monospace;font-size:.75rem;letter-spacing:.09em;
  text-transform:uppercase;opacity:.75;margin:0 0 .3rem}
.pd-intro {max-width:52rem;font-size:1.05rem;line-height:1.6;opacity:.86;margin-bottom:1.5rem}
.pd-card {border:1px solid color-mix(in srgb,currentColor 20%,transparent);
  border-top:3px solid var(--pd-color);border-radius:10px;padding:1rem 1.1rem;
  background:color-mix(in srgb,currentColor 3%,transparent);margin-bottom:.8rem;
  display:flex;flex-direction:column;min-height:12rem}
.pd-card--featured {min-height:0;padding:1.3rem 1.4rem}
.pd-card__model {font-size:.76rem;line-height:1.5;opacity:.8;margin:0}
.pd-card__prediction {font-size:1.45rem;font-weight:700;line-height:1.2;margin:.8rem 0}
.pd-card--featured .pd-card__prediction {font-size:clamp(1.8rem,3.2vw,2.7rem)}
.pd-card__bar {height:6px;border-radius:5px;overflow:hidden;
  background:color-mix(in srgb,currentColor 12%,transparent)}
.pd-card__bar span {display:block;height:100%;background:var(--pd-color)}
.pd-card__score {font-size:.8rem;margin:.6rem 0}
.pd-card__meta {font-size:.75rem;line-height:1.5;opacity:.8;margin:auto 0 0;padding-top:.5rem}
.pd-consensus {border-left:3px solid currentColor;padding:.2rem 0 .2rem 1rem;
  margin:.4rem 0 1.2rem;max-width:60rem;line-height:1.5}
@media(max-width:640px){.pd-card{min-height:0}}
</style>
"""


def result_card(model, prediction, score, *, color, metadata=(), featured=False):
    """Escape all display text and constrain inline style values."""
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError("Expected a six-digit hex color")
    score = max(0.0, min(1.0, float(score)))
    kind = "pd-card pd-card--featured" if featured else "pd-card"
    meta = " · ".join(html.escape(str(value)) for value in metadata)
    return (
        f'<div class="{kind}" style="--pd-color:{color}" role="group" '
        f'aria-label="{html.escape(str(model), quote=True)} result">'
        f'<p class="pd-card__model">{html.escape(str(model))}</p>'
        f'<p class="pd-card__prediction">{html.escape(str(prediction))}</p>'
        f'<div class="pd-card__bar" role="img" aria-label="{score:.0%} softmax score">'
        f'<span style="width:{score * 100:.1f}%"></span></div>'
        f'<p class="pd-card__score">{score:.0%} model score</p>'
        f'<p class="pd-card__meta">{meta}</p></div>'
    )


def agreement(predictions):
    """Report votes descriptively, without treating consensus as ground truth."""
    counts = Counter(predictions)
    if not counts:
        return ""
    if len(counts) == 1:
        return f"All {sum(counts.values())} checkpoints predict {next(iter(counts))}. Agreement does not establish correctness."
    return "The checkpoints disagree: " + ", ".join(f"{name} ({count})" for name, count in counts.most_common()) + "."
