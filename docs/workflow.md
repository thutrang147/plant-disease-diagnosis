# Workflow and artifact provenance

## Local setup and saved evidence

From the repository root, create a local environment for inspecting saved CSVs
or running notebook 04:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements describe dependencies rather than a complete historical
environment lock. The verified augmentation summary can be read without
training, inference, or image downloads:

```bash
python -c "import pandas as pd; print(pd.read_csv('outputs/field_dev_comparison_verified/summary.csv').to_string(index=False))"
```

Saved notebook outputs can also be viewed without execution. Notebooks 02–03
and 05–08 contain Colab training workflows; notebook 04 reads committed
predictions but writes comparison artifacts when run. Notebook 09 performs
fixed-checkpoint inference, and notebook 10 loads images and checkpoints for
visualization. Their saved runs used CPU. Checkpoint and external-artifact
requirements are listed below; none of the checkpoints is tracked in Git.

## Current workflow

Run commands from the repository root so `src` imports resolve. Preparation scripts are retained for provenance and deliberate future dataset construction. They are **not** prerequisites when the committed manifests already exist. In particular, `src/data_prep.py` writes original splits and label mappings, and the verified preparation script can replace derived splits with backups when explicitly requested.

The current verified pair is `src/prepare_field_dev_verified.py` and `src/evaluate_field_dev_verified.py`. The latter validates manifests and loads frozen ResNet18 checkpoints through `load_model`. Baseline model loading also lives in `src/evaluate.py` (ResNet18) and `src/evaluate_vit.py` (timm `vit_small_patch16_224.augreg_in1k`). Field-adapted and mixed-domain loading is implemented in notebooks 06–08. No model factory was substituted or consolidated.

Experiment parameters are defined in notebook configuration cells. The controlled training implementation is `src/controlled_field_mixed.py`; the interactive checkpoint demo is `app/streamlit_app.py`.

The current sequence contains fifteen main notebooks (01–15). Notebooks 11–14 add canonical external evaluation, error analysis, Healthy parent/crop analysis and exploratory spatial sensitivity. Notebook 15 reports the completed controlled three-seed ResNet18 comparison from portable prediction exports; its original Colab execution remains archived. Notebook 09 evaluates
four fixed models on Lab Test and verified Field Dev; notebook 10 reads its
predictions for error analysis and loads the two mixed models for visualization.
Neither performs training. See the [research overview](../README.md) for results
and [methods](methods.md) for evaluation protocols and result provenance.

## Manifests and audit evidence

All paths below are relative to `data/splits/`:

| Files | Purpose |
| --- | --- |
| `lab_train.csv`, `lab_val.csv`, `lab_test.csv` | Fixed lab partitions, including leaf grouping metadata |
| `field_train.csv`, `field_test.csv` | Original 476/47 PlantDoc partitions; retain unchanged |
| `field_adapt_train.csv`, `field_dev.csv` | Current 370/92 verified development workflow |
| `field_dev_protocol.json` | pHash threshold, seed, candidate count, quarantine counts, overlap assertions |
| `field_near_duplicate_candidates.csv` | 20 candidate pairs across original field train/test |
| `field_label_conflicts.csv` | 10 training rows in conflicting-label groups |
| `field_quarantined_train.csv` | 14 excluded training rows and quarantine reasons |
| `label_map.json` | Shared five-class numeric order |
| `dataset_sources.json` | Source names, requested revisions, seed, lab splitting description |
| `split_backups/` | Earlier random and exact-duplicate-grouped manifests/protocols |

Four quarantined training rows are near original Field Test images and ten have label conflicts, according to the saved current protocol. The audit uses Field Test image content to detect contamination; model development does not use Field Test inference or labels for checkpoint selection. The manifests were built on the upstream default branches. The external evaluation workflow pins PlantVillage to `f808f27`, where every manifest row's class label matches and the Lab baseline reproduces its recorded Lab Test result exactly; PlantDoc stays on `v0.1.0`. Do not refresh row-index manifests against a changed upstream dataset.

## Saved result families

Historical output folders stay in place because notebooks and report work may depend on their paths. Folder names distinguish the protocols; they are not redundant copies.

| Output folder under `outputs/` | Provenance |
| --- | --- |
| `resnet18_domain_gap/` | Frozen ResNet18 predictions/reports on Lab Test and original Field Test |
| `vit_small_domain_gap/` | Frozen ViT-Small predictions/reports on those same tests |
| `comparison/` | Notebook 04 aggregate metrics, paired field predictions, plots |
| `field_dev_comparison/` | Historical random split, 96 Dev images |
| `field_dev_comparison_grouped/` | Historical exact-duplicate-grouped split, 95 Dev images |
| `field_dev_comparison_verified/` | Current pHash-grouped split, 92 Dev images |

Each development result family contains its own `evaluation_protocol.json`, including the SHA-256 of the manifest evaluated. The historical `evaluation_set` strings name the then-current `data/splits/field_dev.csv`; they are provenance, not instructions to use today's manifest.

| Result family | Matching Field Dev manifest | SHA-256 |
| --- | --- | --- |
| Random | `split_backups/20261103T072114096478Z/field_dev.csv` | `10f9cb1b8bb48b6062e763de2a7956420edcf6cff85f9a27dcc61a0d4222b435` |
| Exact grouped | `split_backups/20261103T074311335002Z/field_dev.csv` | `3064e691e65879a4251ce728e65a7dbef8ca06e1f413931657a3dd4ffdadf663` |
| Verified | `field_dev.csv` | `2c61790f90214b3a4bbeb5e7f3e6228e6f2c013cab3cfe0b320a28a6aae960e9` |

## Checkpoints and persistent Colab results

Google Drive paths below are relative to `/content/drive/MyDrive/plant-disease-diagnosis/` and are configured in notebook source.

| Notebook | Drive folder / checkpoint |
| --- | --- |
| 02 | `resnet18_baseline/resnet18_lab_best.pt` |
| 03 | `vit_small_baseline/vit_small_lab_best.pt` |
| 05 | `resnet18_aug_{photometric,geometric}/resnet18_best.pt` |
| 06 verified | `field_adaptation_verified/<experiment>/resnet18_field_best.pt` |
| 07 | `vit_small_field_adaptation_verified/<experiment>/vit_small_field_best.pt` |
| 08 | `mixed_domain_verified/<experiment>/mixed_domain_best.pt` |

Notebook 09 additionally requires the two baseline checkpoints, the geometric
ResNet18 source checkpoint, and the R2/V1 mixed checkpoints. It writes
`final_comparison_development/` under the same Drive root, including
`final_comparison_summary.csv`, per-class results, eight prediction CSVs,
checkpoint/manifest hashes in `comparison_protocol.json`, and figures.

Notebook 10 reads `predictions_model1_field_dev.csv` through
`predictions_model4_field_dev.csv` from that directory. Locally, its input
directory is `outputs/final_comparison_development/`; the four-model order is
baseline ResNet18, baseline ViT-Small, geometric + mixed ResNet18, and mixed
ViT-Small. It also requires PlantDoc images, the two mixed checkpoints, and the
original ViT checkpoint for preprocessing. Its local mixed-checkpoint filenames
are `models/resnet18_geometric_mixed_best.pt` and
`models/vit_small_mixed_best.pt`. These are required inputs, not files supplied
by this checkout.

Error-analysis outputs go to `error_analysis_development/` in Drive or
`outputs/error_analysis_development/` locally. They include paired errors,
class-level and high-confidence error tables, eight selected image cases,
Grad-CAM/attention figures, a manual review template, and
`error_analysis_protocol.json`. No completed manual visual interpretations are
recorded in the notebook. The code checks model/split metadata and selected-case
predictions but does not verify both mixed checkpoint hashes against notebook
09's exported record; exact cross-notebook identity depends on preserved files.

Histories, predictions, summaries, plots, and experiment metadata are written alongside the Drive experiments. Preserve them there. `python scripts/download_checkpoints.py --group all` downloads the 16 registered checkpoints (`data/checkpoints.json`) into ignored `models/` and `outputs/`, verifying SHA-256. The six fixed checkpoints use these local names:

| Local filename | Corresponding Drive checkpoint |
| --- | --- |
| `resnet18_lab_best.pt` | `resnet18_baseline/resnet18_lab_best.pt` |
| `vit_small_lab_best.pt` | `vit_small_baseline/vit_small_lab_best.pt` |
| `resnet18_aug_photometric_best.pt` | `resnet18_aug_photometric/resnet18_best.pt` |
| `resnet18_aug_geometric_best.pt` | `resnet18_aug_geometric/resnet18_best.pt` |
| `resnet18_geometric_mixed_best.pt` | `mixed_domain_verified/R2_resnet_geometric/mixed_domain_best.pt` |
| `vit_small_mixed_best.pt` | `mixed_domain_verified/V1_vit_small/mixed_domain_best.pt` |

The augmentation filenames differ locally from Drive; do not rename Drive source paths inside notebooks. The historical field-only checkpoints (A1, A2, ViT V1) are in the registry under `models/`; their histories and the full Notebook 09 prediction exports remain on Drive. The two historical Mixed weights are present locally. Notebook 15's full controlled run and Colab assets have been imported under ignored `outputs/controlled_field_mixed/`; the [guide](notebook15_colab_guide.md) distinguishes these from the compact committed exports. A fresh clone does not include ignored local artifacts.

Notebook 06's A2 epoch-6 summary is saved, but its corresponding epoch-6 training
log line is absent. The saved summary can be reported; the missing log should
not be reconstructed as if it were original execution evidence.

## Re-evaluation without training

Prefer reading saved CSVs and notebook outputs. When deliberately rerunning inference, retain the existing evidence and select a **new** output folder, for example:

```bash
python -m src.evaluate_field_dev_verified --output-dir outputs/recheck_field_dev_verified
```

This evaluates only current Field Dev, using the three local CNN checkpoints. It downloads source images if absent from the Hugging Face cache; it performs no training. To regenerate the already reported baseline test evaluation (not for model selection), use:

```bash
python -m src.evaluate --checkpoint models/resnet18_lab_best.pt --output outputs/recheck_resnet18_domain_gap
python -m src.evaluate_vit --checkpoint models/vit_small_lab_best.pt --output outputs/recheck_vit_small_domain_gap
```

These two commands access original Field Test; do not use their results to select extensions. The saved analysis in notebook 04 can be recomputed from existing predictions without loading models, but its default output directory is the existing `outputs/comparison/`.

### External v1 and inference-view reconciliation

Notebook 11's EXIF-oriented evaluation is canonical. The earlier raw-RGB loader
and its prediction differences are explained in
[Methods: External v1 decoding and result provenance](methods.md#external-v1-decoding-and-result-provenance).
Notebook 14 reads the saved inference cache under
`outputs/research_integration/20261126_reconciliation/` by default. Its tables can
be regenerated from that cache; local source photos and checkpoints are also
required for its qualitative gallery. This directory and the full External v1
package are intentionally not included in a fresh clone.

With the required local evidence available, the following command reconciles
saved predictions and repeats the image-fingerprint duplicate screen without
training or model inference. The screen also requires the local image package
and recorded PlantDoc Arrow cache:

```bash
python -m src.reconcile_research_results
```

To deliberately create a separate inference run:

```bash
python -m src.evaluate_inference_view_sensitivity --output outputs/inference_view_sensitivity/NEW_RUN
```

The inference command refuses existing output directories. It uses the recorded
PlantDoc Arrow cache, verifies original row/class identities and records cache
and pixel hashes. It does not refresh the cache from the Hub; reproducing this
historical run requires the recorded cache as well as local checkpoints and
External v1 images. Reconciliation writes derived comparison CSVs under the
local evidence directory; preserve its original source exports.

## Historical split results and original execution

The earlier random and exact-duplicate-grouped development splits are superseded
by the pHash-grouped split used in canonical Notebook 06. The initial random-split
workflow exposed duplicate overlap; its development scores must not be pooled
with scores on the verified split. Matching split backups, result exports and
manifest hashes remain available in [Saved result families](#saved-result-families).
The superseded preparation/evaluation scripts and predecessor notebooks are no
longer part of the current source tree; their original versions remain in Git
history. Historical reconstruction requires an isolated checkout, matching split
backups and separate output destinations, rather than today's verified manifests.

The earlier External v1 raw-RGB predictions remain available with their
[decoding and metric distinctions](methods.md#external-v1-decoding-and-result-provenance).
Canonical Notebooks 11 and 14 provide the current external evaluation and
inference-view analysis.

The [original executed Colab Notebook 15](../notebooks/archive/15_controlled_field_mixed_colab_executed.ipynb)
is retained byte-for-byte with its recorded hash in
[`data/results/notebook15/provenance.json`](../data/results/notebook15/provenance.json).
It supplies the executed training evidence used by the canonical report and is
not a superseded workflow to discard.

## Dependencies and reproducibility limits

`pip install -r requirements.txt` installs the research and demo dependencies together, including PyTorch, dataset tools, Streamlit and Altair; `ipykernel` supports local VS Code execution. Google Colab supplies `google.colab`; it should not be installed into the macOS environment. Notebook setup cells retain their existing dependency installation commands and rely on the Colab runtime for PyTorch.

`requirements.txt` lists direct dependencies for general installation, with version bounds for the UI libraries. [`requirements-lock.txt`](../requirements-lock.txt) records the Python 3.13, Linux x86_64 environment used for External v3 and supplementary evaluations. This historical snapshot excludes the demo UI dependencies and does not reconstruct every historical training environment. Use the main requirements file for normal installation on macOS, Windows or Linux; use the lock file only to recreate the recorded Linux evaluation environment. Record resolved dataset SHAs, package versions, runtime/hardware, source commit, split hashes, and checkpoint metadata for future experiments.

### Reproduce evaluation and analysis results

```bash
bash scripts/reproduce_results.sh
bash scripts/reproduce_results.sh --all --output-root reproduction/new_run
```

The default command reruns model inference and feeds its generated predictions to error analysis, secondary-metric intervals, class-boundary sensitivity, occlusion comparison and paired AdaBN statistics. Weight interpolation uses the newly generated Lab-retention summary. The 24-epoch budget summary uses committed training exports by default; `--all` regenerates the exploratory training runs and their reference runs before creating the summary. Generated CSVs are compared with the corresponding committed evidence. Existing output directories are reused, so select a new output root after changing inputs or code. Run `bash scripts/reproduce_results.sh --help` for options. The complete workflow accesses public datasets/checkpoints and performs inference; it is separate from the saved-evidence tests and read-only repository audit.

The six 24-epoch controlled training exports are in
[`data/results/controlled_finetuning_24epochs/`](../data/results/controlled_finetuning_24epochs/),
with one `field_only_s<seed>/` or `mixed_s<seed>/` directory for seeds 42–44.
Each contains the development history, selected-partition scores, predictions
and run protocol. `analyze_mixed_budget.py` reads this directory by default;
`reproduce_results.sh --all` writes the corresponding fresh runs under
`<output-root>/controlled_finetuning_24epochs/`.

The saved [`mixed_budget_summary/protocol.json`](../data/results/mixed_budget_summary/protocol.json)
retains its original `runs` value, `data/results/mixed_budget_amendment`.
That historical path now corresponds to `data/results/controlled_finetuning_24epochs/`;
the relocation preserves all original export bytes and does not change the
recorded training or evaluation protocol.

Some runtime evidence is present: notebook 02 records Python 3.12.13, PyTorch
2.10.0+cu128, and torchvision 0.25.0+cu128; ViT notebooks record timm 1.0.26,
and later setup cells explicitly install that version. These partial records
do not constitute a complete environment lock.

### Verify saved evidence

```bash
python -m unittest discover -s tests -v
python scripts/audit_repository.py
python scripts/audit_repository.py --include-local-results
```

These commands check saved evidence and code without rerunning dataset training
or inference. The repository audit covers notebook schemas, code syntax, local
imports, manifest consistency, links and available prediction arithmetic; it
does not certify a complete Colab runtime, demo execution or image-content
independence. Demo tests can be skipped when Streamlit has not been installed.
`scripts/audit_notebook15_results.py` additionally checks the full imported
controlled run and original asset bundle when available; its access requirements
and derived audit destination are documented in the [Notebook 15 guide](notebook15_colab_guide.md).
Missing original artifacts are access limitations, not passed checks.

GitHub Actions runs the unit tests and repository audit on pushes to `main`,
pull requests and manual dispatch. The workflow uses Python 3.12 and CPU PyTorch,
with Hugging Face network access disabled. It includes reconstruction of the Lab
and verified FieldDev splits from committed metadata. The real-image demo smoke
test requires local checkpoints and `DEMO_SMOKE=1`, so it is skipped in CI.


## Evaluation package organization and distribution

Evaluation v2 remains at `data/external_evaluation/tomato_field_eval_v2/`. Keep its
builder and validator adjacent: the builder imports the validator and copies both
into a newly built package. Notebook 13 calls the validator at that existing path.
`validation.json` is the preserved build-time evidence, rather than a disposable
latest-run log; moving it would also break the package hash inventory.

The repository allowlists only `README.md`, `build_dataset.py`, `validate_dataset.py`
and `class_mapping.json` from this private package. The full manifest contains
original annotation/reviewer metadata and stays intentionally ignored with all
images, parents, input workbooks and provenance. Public split manifests under
`data/splits/` and portable results under `data/results/` remain versioned. No
reproducibility script needs to be force-added or moved into another directory.

Validate the authorized local package from the repository root without creating
bytecode or replacing its build-time report:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python data/external_evaluation/tomato_field_eval_v2/validate_dataset.py data/external_evaluation/tomato_field_eval_v2
```

Public code and saved-result reproducibility are distinct from image
redistribution. Historical Git commits contain External v1 photographs, and
some notebook galleries and derived PlantDoc figures include third-party
photos. A source snapshot without Git history does not automatically clear
embedded galleries. Do not distribute the entire local directory, which also
contains ignored private evaluation packages, source photos and checkpoints.
The [Data Notice](../DATA_NOTICE.md) records dataset terms and distribution
boundaries.
