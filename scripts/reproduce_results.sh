#!/usr/bin/env bash
# Reproduce inference and statistical results, comparing generated CSVs with committed evidence.
#
#   bash scripts/reproduce_results.sh          # inference + analysis; saved training exports for the budget summary
#   bash scripts/reproduce_results.sh --all    # also regenerate exploratory training/probe results
#   bash scripts/reproduce_results.sh --output-root reproduction/fresh_run
#
# Requires: pip install -r requirements.txt (or requirements-lock.txt on Linux x86_64), internet access to
# Google Drive and Hugging Face (about 4 GB of datasets and checkpoints on first use). Outputs go to
# reproduction/ (git-ignored); committed results are not touched. Inference re-runs are expected to match
# within 1e-4; training re-runs (--all) can differ across hardware, so their tolerance is looser.
# Existing result directories are reused and compared. Choose a new --output-root after changing inputs/code.
set -euo pipefail
cd "$(dirname "$0")/.."

ALL=0
OUT=reproduction
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) ALL=1; shift ;;
    --output-root)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "--output-root requires a directory" >&2; exit 2
      fi
      OUT=$2; shift 2 ;;
    --help|-h)
      echo "Usage: bash scripts/reproduce_results.sh [--all] [--output-root DIRECTORY]"
      echo "Default: rerun inference and analyses; reuse committed training exports for the 24-epoch summary."
      echo "--all: also rerun exploratory training and summarize those newly generated runs."
      echo "Existing outputs are reused; select a new output root for a fresh run."
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
# Keep generated output outside the committed evidence and source directories.
OUT=$(python -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$OUT")
python -c '
import sys
from pathlib import Path
root, out = Path.cwd(), Path(sys.argv[1])
protected = [root / p for p in ("data", "src", "scripts", "tests", "notebooks", "docs", "app", "archive", ".git", "models", "outputs")]
if out == root or any(out == p or out.is_relative_to(p) or p.is_relative_to(out) for p in protected):
    sys.exit("Output root must be separate from source, checkpoints and saved research evidence")
' "$OUT"
mkdir -p "$OUT"
status=0

python scripts/download_checkpoints.py
python -m unittest discover -s tests

run() {  # name, atol, script, extra args...
  local name=$1 atol=$2 script=$3; shift 3
  if [[ -e "$OUT/$name" ]]; then echo "skip $name (exists)"; else python "scripts/$script" --output "$OUT/$name" "$@"; fi
  python scripts/compare_reproduction.py "data/results/$name" "$OUT/$name" --atol "$atol" || status=1
}

run notebook15_lab_retention 1e-4 evaluate_notebook15_lab_retention.py \
    --run outputs/controlled_field_mixed/controlled_resnet18_s42_43_44_v1 --baseline models/resnet18_lab_best.pt
run external_v3_plantseg 1e-4 evaluate_external_v3_plantseg.py
run external_v3_error_analysis 1e-4 analyze_external_v3_errors.py \
    --predictions "$OUT/external_v3_plantseg/predictions.csv"
run external_v3_secondary_metrics 1e-4 analyze_external_v3_secondary.py \
    --predictions "$OUT/external_v3_plantseg/predictions.csv"
run weight_interpolation 1e-4 evaluate_weight_interpolation.py \
    --retention-summary "$OUT/notebook15_lab_retention/lab_retention_summary.csv"
run lesion_reliance 1e-4 evaluate_lesion_reliance.py
run occlusion_control 1e-4 evaluate_occlusion_control.py
run occlusion_subset 1e-4 analyze_occlusion_subset.py \
    --lesion-predictions "$OUT/lesion_reliance/occlusion_predictions.csv" \
    --control-predictions "$OUT/occlusion_control/control_predictions.csv"
run external_v3_label_merge 1e-4 analyze_external_v3_label_merge.py \
    --predictions "$OUT/external_v3_plantseg/predictions.csv"
run lab_split_duplicates 1e-4 audit_lab_split_duplicates.py
run nb15_sealed_field_dev 1e-4 check_nb15_sealed_field_dev.py
run adabn 1e-4 evaluate_adabn.py
run adabn_paired 1e-4 analyze_adabn.py --predictions "$OUT/adabn/predictions.csv"
budget_runs=data/results/controlled_finetuning_24epochs
training_reference=data/results/training_budget/selected_results.csv
mixed_reference=data/results/mixed_budget/selected_results.csv
summary_tolerance=1e-4
if [[ $ALL == 1 ]]; then
  run frozen_foundation_probe 1e-3 evaluate_frozen_foundation_probe.py --backbones dinov2_vits14 dinov2_vitb14
  run lpft_architecture 2e-2 explore_lpft_architecture.py
  run training_budget 2e-2 explore_training_budget.py
  run mixed_budget 2e-2 explore_mixed_budget.py
  for spec in "field_only 42" "field_only 43" "field_only 44" "mixed 42" "mixed 43" "mixed 44"; do
    set -- $spec
    run "controlled_finetuning_24epochs/${1}_s$2" 2e-2 explore_mixed_budget.py --condition "$1" --seed "$2"
  done
  budget_runs="$OUT/controlled_finetuning_24epochs"
  training_reference="$OUT/training_budget/selected_results.csv"
  mixed_reference="$OUT/mixed_budget/selected_results.csv"
  summary_tolerance=2e-2
else
  echo "24-epoch summary: analyzing committed training exports; use --all to regenerate them."
fi
run mixed_budget_summary "$summary_tolerance" analyze_mixed_budget.py \
    --runs-dir "$budget_runs" --training-budget-results "$training_reference" \
    --mixed-budget-results "$mixed_reference"

if [[ $status == 0 ]]; then echo "All re-runs match the committed results."; else echo "Some re-runs differ; see above."; fi
exit $status
