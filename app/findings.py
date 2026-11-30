"""Research-tab tables and charts derived from saved evidence; no model inference."""

from pathlib import Path

import altair as alt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXED_MODELS = {
    "resnet18_lab": "ResNet18 · Lab baseline",
    "vit_small_lab": "ViT-Small · Lab baseline",
    "resnet18_geometric_mixed": "ResNet18 · Geometric + Mixed",
    "vit_small_mixed": "ViT-Small · Mixed",
}
CONDITIONS = {"field_only": "Field-only", "mixed": "Mixed"}


def load_tables(root=ROOT):
    """Keep five-class Lab/Field metrics separate from disease-only External v3."""
    results = root / "data/results"
    gap = pd.read_csv(root / "outputs/final_comparison_development/final_comparison_summary.csv")
    gap = gap[gap.partition.isin(["lab_test", "field_dev"])].copy()
    gap["evaluation"] = gap.partition.map({"lab_test": "Lab Test", "field_dev": "Field Dev"})
    external = pd.read_csv(results / "external_v3_plantseg/metrics.csv")
    external = external[external.model.isin(FIXED_MODELS)].copy()
    external["checkpoint"] = external.model.map(FIXED_MODELS)
    external["training"] = external.model.map(lambda key: "Lab only" if key.endswith("_lab") else "Field-adapted")
    retention = pd.read_csv(results / "notebook15_lab_retention/lab_retention_summary.csv")
    retention = retention[retention.partition.eq("lab_test")].copy()
    retention = retention.rename(columns={"macro_f1_mean": "macro_f1", "macro_f1_sd": "run_sd"})
    retention["evaluation"] = "Lab Test"
    from src.controlled_field_report import load_evidence
    evidence = load_evidence(root)["summary"]
    field = (evidence.groupby("condition").macro_f1.agg(macro_f1="mean", run_sd="std").reset_index())
    field["evaluation"] = "Historical Field Test"
    controlled = pd.concat([retention[["condition", "evaluation", "macro_f1", "run_sd"]], field], ignore_index=True)
    controlled["condition"] = controlled.condition.map(CONDITIONS)
    controlled["low"] = controlled.macro_f1 - controlled.run_sd
    controlled["high"] = controlled.macro_f1 + controlled.run_sd
    intervals = pd.read_csv(results / "supplementary_statistics/notebook15_paired_bootstrap.csv")
    field_interval = intervals[(intervals.test_subset == "all_47") & (intervals.metric == "macro_f1")].iloc[0]
    return {"gap": gap, "external": external, "controlled": controlled,
            "field_interval": field_interval.to_dict()}


def gap_chart(frame):
    return alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=280)),
        yOffset=alt.YOffset("evaluation:N", sort=["Lab Test", "Field Dev"]),
        x=alt.X("macro_f1:Q", title="Five-class macro-F1", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("evaluation:N", scale=alt.Scale(domain=["Lab Test", "Field Dev"], range=["#257de0", "#c55b13"]),
                        title=None),
        tooltip=["model:N", "evaluation:N", alt.Tooltip("macro_f1:Q", format=".4f"), "images:Q"],
    ).properties(height=300)


def external_chart(frame):
    base = alt.Chart(frame).encode(
        y=alt.Y("checkpoint:N", title=None, axis=alt.Axis(labelLimit=280)),
        color=alt.Color("training:N", scale=alt.Scale(domain=["Lab only", "Field-adapted"], range=["#257de0", "#c55b13"]),
                        title=None),
        tooltip=["checkpoint:N", "n:Q", "correct:Q", alt.Tooltip("accuracy:Q", format=".3f"),
                 alt.Tooltip("macro_f1_disease:Q", title="Disease macro-F1", format=".3f")],
    )
    intervals = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("accuracy_ci_low:Q", scale=alt.Scale(domain=[0, 1]), title="Accuracy · Wilson 95% interval"),
        x2="accuracy_ci_high:Q")
    points = base.mark_point(filled=True, size=110).encode(x="accuracy:Q")
    return (intervals + points).properties(height=230)


def controlled_chart(frame):
    base = alt.Chart(frame).encode(
        y=alt.Y("evaluation:N", title=None, sort=["Lab Test", "Historical Field Test"]),
        yOffset=alt.YOffset("condition:N", sort=["Field-only", "Mixed"]),
        color=alt.Color("condition:N", scale=alt.Scale(domain=["Field-only", "Mixed"], range=["#257de0", "#c55b13"]), title=None),
        tooltip=["condition:N", "evaluation:N", alt.Tooltip("macro_f1:Q", format=".4f"),
                 alt.Tooltip("run_sd:Q", title="Run SD, 3 seeds", format=".4f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("macro_f1:Q", title="Five-class macro-F1 · mean ± run SD", scale=alt.Scale(domain=[0, 1])))
    error = base.mark_rule(color="gray", strokeWidth=2).encode(x="low:Q", x2="high:Q")
    return (bars + error).properties(height=220)
