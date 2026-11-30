"""Research demo: verified-checkpoint predictions and source-backed findings.

Run from the repository root: streamlit run app/streamlit_app.py
Install research dependencies first, then pip install -r app/requirements.txt.
Optional local photos go in app/examples/ (ignored by Git).
"""
from __future__ import annotations

import html
from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app import findings  # noqa: E402
from app.components import ARCH_COLORS, CSS, agreement, result_card  # noqa: E402
from src.inference import (  # noqa: E402
    CLASS_NAMES, grad_cam, load_checkpoint, model_view, overlay, predict, prepare, registry, sha256,
)

DEMO_MODELS = {
    "resnet18_lab": "ResNet18 · Lab baseline",
    "vit_small_lab": "ViT-Small · Lab baseline",
    "resnet18_geometric_mixed": "ResNet18 · Geometric + Mixed (Notebook 08)",
    "vit_small_mixed": "ViT-Small · Mixed (Notebook 08)",
    "nb15_field_only_s42": "ResNet18 · Field-only, controlled (Notebook 15, seed 42)",
    "nb15_mixed_s42": "ResNet18 · Mixed, controlled (Notebook 15, seed 42)",
}
EXAMPLES = {"Field Test (PlantDoc, 47 images)": "field_test", "Lab Test (PlantVillage, 1,692 images)": "lab_test"}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def entries():
    return {entry["key"]: entry for entry in registry()}


def file_signature(path):
    path = Path(path)
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def model_signature(key):
    records = entries()
    record = records[key]
    signature = (record["sha256"], file_signature(ROOT / record["local_path"]))
    if "vit" in key:
        source = records["vit_small_lab"]
        signature += (source["sha256"], file_signature(ROOT / source["local_path"]))
    return signature


@st.cache_resource(show_spinner=False)
def load(key, signature):
    """Verify registered weights; replaced files invalidate the resource cache."""
    records = entries()
    record = records[key]
    path = ROOT / record["local_path"]
    if sha256(path) != record["sha256"]:
        raise ValueError(f"{path.name} does not match its registered SHA-256")
    vit_config = None
    if "vit" in key:
        source = records["vit_small_lab"]
        source_path = ROOT / source["local_path"]
        if sha256(source_path) != source["sha256"]:
            raise ValueError("ViT source checkpoint does not match its registered SHA-256")
        vit_config = load_checkpoint(source_path)[2].get("preprocessing_config")
    return load_checkpoint(path, vit_config)


@st.cache_data(show_spinner=False, max_entries=64)
def prediction(key, signature, image_bytes):
    model, transform, _ = load(key, signature)
    return predict(model, transform, prepare(Image.open(BytesIO(image_bytes))))


@st.cache_data(show_spinner=False, max_entries=32)
def explanation(key, signature, image_bytes, target):
    model, transform, _ = load(key, signature)
    image = prepare(Image.open(BytesIO(image_bytes)))
    cam = grad_cam(model, transform, image, target)
    return overlay(image, cam, transform=transform)


@st.cache_data(show_spinner=False)
def measured_scores():
    lab = pd.read_csv(ROOT / "data/results/lab_split_duplicates/lab_test_clean_vs_all.csv")
    lab = lab[lab.subset.eq("all")].set_index("model").macro_f1
    v3 = pd.read_csv(ROOT / "data/results/external_v3_plantseg/metrics.csv").set_index("model")
    return pd.DataFrame({"Lab Test macro-F1": lab, "External v3 accuracy": v3.accuracy,
                         "External v3 disease macro-F1": v3.macro_f1_disease})


@st.cache_data(show_spinner=False)
def research_tables():
    return findings.load_tables(ROOT)


@st.cache_resource(show_spinner="Loading the example dataset (first use may download it)…")
def example_dataset(split):
    from src.dataset import PlantDiseaseDataset
    return PlantDiseaseDataset(ROOT / "data/splits" / f"{split}.csv", transform=lambda image: image)


def architecture_color(key):
    try:
        theme = st.context.theme.type
    except AttributeError:
        theme = "light"
    return ARCH_COLORS.get(theme, ARCH_COLORS["light"])["vit" if "vit" in key else "resnet18"]


def read_photo():
    """Return a prepared photo and optional dataset label; never save uploads."""
    examples = sorted(p for p in (ROOT / "app/examples").glob("*") if p.suffix.lower() in PHOTO_SUFFIXES and p.is_file())
    sources = ["Upload a photo", "Example from the project's test sets"]
    if examples:
        sources.append("Local demo photos")
    source = st.sidebar.radio("Source", sources)
    truth = None
    try:
        if source == "Upload a photo":
            upload = st.file_uploader("Tomato leaf photo", type=["jpg", "jpeg", "png", "webp"],
                                      help="Choose a clear photo of a leaf. Uploads stay in memory.")
            if upload is None:
                return None, None
            image = prepare(Image.open(upload))
        elif source == "Local demo photos":
            selected = st.pills("Example photo", [p.name for p in examples], default=examples[0].name)
            if selected is None:
                return None, None
            image = prepare(Image.open(ROOT / "app/examples" / selected))
        else:
            split = EXAMPLES[st.sidebar.selectbox("Test set", list(EXAMPLES))]
            dataset = example_dataset(split)
            index = st.sidebar.number_input("Image index", 0, len(dataset) - 1, 0, step=1)
            image = prepare(dataset[int(index)][0])
            truth = CLASS_NAMES[int(dataset.metadata.label_id.iloc[int(index)])]
        return image, truth
    except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not open the photo or dataset: {error}")
        return None, None


def render_demo():
    records = entries()
    available = {key: label for key, label in DEMO_MODELS.items()
                 if key in records and (ROOT / records[key]["local_path"]).is_file()}
    if not available:
        st.info("Download the registered checkpoints with `python scripts/download_checkpoints.py` to try a photo. "
                "The Research findings tab works without checkpoints.")
        return
    st.sidebar.header("Compare checkpoints")
    key = st.sidebar.selectbox("Checkpoint", list(available), format_func=available.get)
    compare = st.sidebar.checkbox("Compare all available models", value=True)
    show_maps = st.sidebar.toggle("Show explanation maps", value=False)
    st.sidebar.caption("Standard inference · 224 × 224 model inputs")
    image, truth = read_photo()
    if image is None:
        st.info("Upload a photo or select a test-set example to compare the model predictions.")
        return
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()
    outcomes = {}
    with st.spinner("Verifying checkpoints and classifying…"):
        for candidate in available if compare else [key]:
            try:
                signature = model_signature(candidate)
                outcomes[candidate] = (prediction(candidate, signature, image_bytes), signature)
            except (ValueError, OSError, RuntimeError) as error:
                outcomes[candidate] = str(error)
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("Your photo")
        st.image(image, width="stretch")
        if truth:
            st.caption(f"Dataset label: {truth}")
    outcome = outcomes[key]
    with right:
        st.subheader("Featured prediction")
        if isinstance(outcome, str):
            st.error(f"Checkpoint unavailable: {outcome}")
        else:
            probs, signature = outcome
            top = int(probs.argmax())
            st.html(result_card(available[key], CLASS_NAMES[top], probs[top],
                                color=architecture_color(key), metadata=["Standard inference", "Five-class model"], featured=True))
            st.caption("The model score is an uncalibrated softmax value, not a probability that the diagnosis is correct.")
            table = pd.DataFrame({"Class": CLASS_NAMES, "Model score": probs}).sort_values("Model score", ascending=False)
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Model score": st.column_config.ProgressColumn(
                             "Model score", min_value=0.0, max_value=1.0, format="%.3f")})
            if show_maps:
                if "vit" in key:
                    _, transform, _ = load(key, signature)
                    st.image(model_view(image, transform), width="stretch", caption="224 × 224 region seen by this ViT")
                    st.caption("This is the model input view, not an attention or attribution map.")
                else:
                    target = st.selectbox("Grad-CAM class", CLASS_NAMES, index=top)
                    st.image(explanation(key, signature, image_bytes, CLASS_NAMES.index(target)), width="stretch",
                             caption=f"Grad-CAM · {target} · standard 224 × 224 view")
                    st.caption("ResNet18 Grad-CAM peaks fall on PlantSeg lesions in 0.58–0.66 of images, "
                               "below a centre-point prior (0.74). These maps do not reliably establish where the model looks.")
    if compare:
        st.divider()
        st.subheader("Each checkpoint, side by side")
        successful = [CLASS_NAMES[int(result[0].argmax())] for result in outcomes.values() if not isinstance(result, str)]
        st.html(f'<p class="pd-consensus">{html.escape(agreement(successful))}</p>')
        scores = measured_scores()
        rows = []
        items = list(outcomes.items())
        for start in range(0, len(items), 3):
            for column, (candidate, result) in zip(st.columns(3), items[start:start + 3]):
                with column:
                    if isinstance(result, str):
                        st.error(f"{available[candidate]}: {result}")
                        rows.append({"Checkpoint": available[candidate], "Prediction": "Unavailable", "Status": result})
                        continue
                    values = result[0]
                    winner = int(values.argmax())
                    score = scores.loc[candidate]
                    st.html(result_card(available[candidate], CLASS_NAMES[winner], values[winner],
                                        color=architecture_color(candidate),
                                        metadata=[f"Lab Test F1 {score['Lab Test macro-F1']:.3f}",
                                                  f"External v3 accuracy {score['External v3 accuracy']:.3f}"]))
                    rows.append({"Checkpoint": available[candidate], "Prediction": CLASS_NAMES[winner],
                                 "Model score": float(values[winner]), "Lab Test macro-F1": score['Lab Test macro-F1'],
                                 "External v3 accuracy": score['External v3 accuracy'], "Status": "Verified"})
        with st.expander("Comparison table and checkpoint identity"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Only registered checkpoints with matching SHA-256 hashes are used. "
                       "The Notebook 15 cards show seed 42, not the three-seed average.")


def render_findings():
    tables = research_tables()
    st.caption("Saved experiment results · no image upload, checkpoint loading or new model inference required")
    st.html('<p class="pd-eyebrow">Finding 1 · lab → field</p>')
    st.subheader("Laboratory performance does not transfer")
    st.write("The same four fixed checkpoints perform very differently on Lab Test and Field Dev. "
             "Field Dev selected the adapted checkpoints, so its scores are development results.")
    st.altair_chart(findings.gap_chart(tables["gap"]), width="stretch")
    with st.expander("Domain-gap data and source"):
        st.dataframe(tables["gap"][["model", "evaluation", "macro_f1", "images"]], hide_index=True, width="stretch")
        st.caption("Source: outputs/final_comparison_development/final_comparison_summary.csv. "
                   "Five-class macro-F1; Lab Test n=1,692, Field Dev n=92.")
    st.divider()
    st.html('<p class="pd-eyebrow">Finding 2 · External v3</p>')
    st.subheader("Adaptation changes the errors more than the accuracy")
    st.write("On 486 External v3 images, adaptation changes class-level errors and improves disease macro-F1 "
             "modestly. The primary accuracy comparisons do not establish an improvement.")
    st.altair_chart(findings.external_chart(tables["external"]), width="stretch")
    with st.expander("External v3 data and source"):
        st.dataframe(tables["external"][["checkpoint", "correct", "n", "accuracy", "macro_f1_disease"]], hide_index=True, width="stretch")
        st.caption("Source: data/results/external_v3_plantseg/metrics.csv. Four disease classes; no Healthy images. "
                   "The models retain five-class heads, and Healthy predictions count as errors. "
                   "Disease macro-F1 is distinct from five-class Lab/Field macro-F1.")
    st.divider()
    st.html('<p class="pd-eyebrow">Finding 3 · controlled fine-tuning</p>')
    st.subheader("Lab rehearsal protects laboratory performance")
    st.write("Field-only and Mixed share initialization, Field-image exposure, update budgets and a selection epoch. "
             "Mixed adds Lab data and computation. Across three seeds, its clearest benefit is Lab retention.")
    st.altair_chart(findings.controlled_chart(tables["controlled"]), width="stretch")
    interval = tables["field_interval"]
    st.caption(f"Historical Field Test Δ macro-F1 (Mixed − Field-only): "
               f"{interval['mixed_minus_field_only_seed_mean']:+.3f}; paired bootstrap 95% CI "
               f"[{interval['bootstrap_95ci_low']:+.3f}, {interval['bootstrap_95ci_high']:+.3f}]. "
               "No clear field advantage is established; this does not demonstrate equivalence. "
               "Chart error bars show run SD, not confidence intervals. The three seeds share the same test images.")
    with st.expander("Controlled-comparison data and sources"):
        st.dataframe(tables["controlled"][["evaluation", "condition", "macro_f1", "run_sd"]], hide_index=True, width="stretch")
        st.caption("Sources: data/results/notebook15 original prediction exports, notebook15_lab_retention/"
                   "lab_retention_summary.csv and supplementary_statistics/notebook15_paired_bootstrap.csv. "
                   "Notebook 15 used the historical 8-epoch budget; later 24-epoch runs are exploratory.")


def main():
    st.set_page_config(page_title="Tomato leaf research demo", page_icon="🍅", layout="wide")
    st.html(CSS)
    st.html('<p class="pd-eyebrow">PlantVillage → PlantDoc · CNN and Vision Transformer</p>')
    st.title("Tomato leaves, from lab to field")
    st.html('<p class="pd-intro">Compare what laboratory-trained and field-adapted models predict for one photo, '
            'then explore the experiments behind their results.</p>')
    st.caption("Research demo · five tomato leaf classes · not an agronomic diagnosis tool")
    with st.expander("How to read the predictions"):
        st.write("On 486 External v3 images the ten pre-registered checkpoints score 41–44% accuracy. "
                 "A high softmax score or agreement between models does not establish a correct diagnosis. "
                 "Examples from test sets illustrate saved research; they are not a new evaluation.")
    demo, research = st.tabs(["Try a photo", "Research findings"])
    with demo:
        render_demo()
    with research:
        render_findings()


main()
