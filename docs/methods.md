# Methods at a glance

This page puts every training and evaluation setting in one place, so the comparisons can be judged
without reading the notebooks. Values come from the saved notebook code and outputs; cell references
point to where they can be checked.

## Data

| Partition | Images (H / EB / LB / BS / SLS) | Role |
| --- | --- | --- |
| Lab Train (PlantVillage) | 5,365 (1012 / 640 / 1221 / 1363 / 1129) | Lab training; Lab rehearsal in Mixed runs |
| Lab Validation | 1,341 (253 / 160 / 306 / 340 / 282) | Lab checkpoint selection; retention monitoring |
| Lab Test | 1,692 (326 / 200 / 382 / 424 / 360) | Lab evaluation (original PlantVillage test split) |
| Field Adapt Train (PlantDoc) | 370 (44 / 60 / 79 / 80 / 107) | Supervised adaptation |
| Field Dev | 92 (11 / 16 / 20 / 18 / 27) | Adaptation checkpoint selection (development, optimistic) |
| Field Test | 47 (8 / 9 / 10 / 9 / 11) | Original PlantDoc test split; **inspected since Notebook 04** |
| External v1 | 62 = 16 self-collected Healthy + 46 online disease | Source and class fully confounded; report by stratum |
| Healthy v2 | 57 Healthy (8 originals + 49 crops from 23 parents / 21 scenes) | Healthy recognition only |
| External v3 (PlantSeg) | 486 (0 / 151 / 148 / 97 / 90) | Locked, pre-registered disease-only evaluation; screened against all PlantDoc and PlantVillage tomato rows (exact or pHash ≤ 10 excluded) |

Lab splits use `StratifiedGroupKFold` on PlantVillage `leaf_id`. Some images (1,510 / 378 / 465 in
train / val / test) have no reliable leaf group and are their own group, so same-leaf duplicates across
Lab partitions cannot be ruled out. PlantDoc Adapt/Dev are separated by pHash (Hamming ≤ 4)
connected components. 14 training rows were quarantined: 4 near Field Test images and 10 with conflicting labels.

## Training recipes

| Run | Notebook | Init | Trainable in adaptation stage | Batch | LR (head / backbone) | Precision | Epochs | Selection | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18 Lab baseline | 02 | ImageNet-1K V1 | head 3 ep, then all 11.18 M | 32 | 1e-3 → 5e-4 / 1e-4 | fp32 | 3 + 5 | Lab Val macro-F1 | FT 4/5 |
| ViT-Small Lab baseline | 03 | AugReg in1k | head 3 ep, then all 21.67 M | 16 | 1e-3 → 5e-5 / 1e-5 | AMP fp16 | 3 + 5 | Lab Val macro-F1 | FT 3/5 |
| ResNet18 geometric aug | 05 | ImageNet-1K V1 | as baseline + geometric aug | 32 | as baseline | fp32 | 3 + 5 | Lab Val macro-F1 | FT 5/5 |
| A1 / A2 Field-only (ResNet) | 06 | Lab baseline / geometric | `layer4`+fc = 8.40 M (**75%**) | 32 | 1e-4 / 1e-5 | fp32, BN frozen | 2 + ≤6 | Field Dev macro-F1 | 6/6, 6/6 |
| V1 Field-only (ViT) | 07 | ViT Lab baseline | last block+norm+head = 1.78 M (**8%**) | 16 | 1e-4 / 1e-5 | AMP | 2 + ≤6 | Field Dev macro-F1 | 5/6 |
| R1 / R2 / V1 Mixed | 08 | as A1 / A2 / V1 | as above | 16+16 (ViT 8+8) | as above | as above | 2 + ≤6, 185 Field + 185 Lab per epoch | Field Dev macro-F1 | 6/6 for all |
| Controlled Field-only / Mixed | 15 | ResNet Lab baseline | `layer4`+fc | 16 Field (+ Lab batch in Mixed) | 1e-4 / 1e-5 | fp32, BN frozen | 2 + 6, all 370 Field per epoch | shared epoch, mean pair Dev macro-F1 | 8, 7, 8 of 8 |

Things to keep in mind when comparing these runs:

- **ResNet vs ViT** differ in pretraining recipe, preprocessing, batch size, precision and, during
  adaptation, the share of parameters updated (75% vs 8%). Differences in Lab retention can
  follow from the trainable share alone.
- **Budget.** Almost every adaptation run selected its last or second-to-last epoch while Field Dev
  was still rising. The results describe a low-budget fine-tuning regime (Notebook 15: 192 updates)
  rather than converged models.
- **Historical Field-only vs Mixed (06 vs 08)** differ in Field exposure (370 vs 185 per epoch) and stop
  independently. With the same initialization (A1 vs R1), Mixed was already lower on Field Dev
  (0.4119 vs 0.3523) but retained Lab much better (Lab Val 0.8185 vs 0.9556).

## Evaluation and statistics

- Metrics: accuracy, five-class macro-F1 (absent predictions score F1 = 0), per-class precision and
  recall with **correct/total counts**. Per-class denominators on Field Test are 8–11, so one image
  changes a class recall by 9–12.5 percentage points.
- External v1 is reported **by stratum**: Healthy recognition on 16 self-collected images, and
  4-class accuracy / macro-F1 on 46 online disease images
  (`data/results/supplementary_statistics/external_v1_by_stratum.csv`).
- Paired comparisons use exact McNemar tests with **Holm adjustment** across the reported family
  (`mcnemar_holm.csv`). Notebook 15 uses an image-level paired bootstrap of the seed-mean difference
  (`notebook15_paired_bootstrap.csv`).
- Softmax confidence is reported as-is. It is not calibrated; ECE on 47–62 images is unstable, so calibration
  is reported on External v3 (486 images; `data/results/external_v3_error_analysis/calibration.csv`).
- Grad-CAM (ResNet) and last-block CLS attention (ViT) in Notebook 10 are qualitative. PlantDoc has no lesion
  annotations; ResNet18 Grad-CAM is quantified against PlantSeg lesion masks on External v3
  (`data/results/lesion_reliance/`). Raw CLS attention is not a faithful attribution method, so no claim is made
  about where the ViT looks.

Regenerate the supplementary statistics (no models required):

```bash
python -m src.supplementary_analysis --output data/results/supplementary_statistics_rerun
```

## External v1 decoding and result provenance

[Notebook 11](../notebooks/11_external_evaluation.ipynb) is the canonical External v1
evaluation. It applies `ImageOps.exif_transpose` before RGB conversion. The earlier
combined evaluation converted images to RGB without applying EXIF orientation;
its saved predictions remain in the
[earlier-loader result exports](../outputs/external_confirmatory_eval/SUPERSEDED.md).
Both evaluated the same
62 image IDs in the same order, with the same labels and image-file hashes. The two
manifest files differ only in line endings.

These decoding conventions produce the following saved results; each entry is
accuracy / five-class macro-F1:

| Model | Canonical: EXIF transpose, then RGB | Earlier: RGB without EXIF transpose |
| --- | --- | --- |
| ResNet18 Lab baseline | 0.3065 / 0.2406 | 0.3065 / 0.2456 |
| ViT-Small Lab baseline | 0.4355 / 0.4157 | 0.4516 / 0.4346 |
| ResNet18 Geometric + Mixed | 0.5323 / 0.4882 | 0.5323 / 0.4882 |
| ViT-Small Mixed | 0.5161 / 0.4808 | 0.5000 / 0.4710 |

Reconciliation with the same local frozen checkpoints reproduced both loaders'
predictions. All 11 differing image–model predictions occur on self-collected
Healthy photographs with EXIF orientation 6; none of the 46 online disease-image
predictions differs. These are **prediction differences**, not changes to ground
truth. The canonical Healthy counts are 0/16, 5/16, 12/16 and 13/16 in the table's
model order. The earlier loader reports 12/16 for both Mixed models.

Consequently, the committed predictions in `outputs/external_confirmatory_eval/`
can reproduce disease-stratum statistics. Their Healthy and pooled results must
retain the `upstream_raw_rgb` protocol label rather than being substituted for
Notebook 11. Standard-inference probabilities reproduced their respective saved
runs within 0.000004; matching an aggregate accuracy alone does not establish that
predictions or confidence values are identical. The original combined evaluation
did not record checkpoint SHA-256 values. Reproduction supports consistency with
the local weights, but does not establish byte identity of its original weights.
The local checkpoint identities are recorded in [`data/checkpoints.json`](../data/checkpoints.json).

### External v1 duplicate-screen scope

The earlier screen covered 476 original PlantDoc training rows and omitted Field
Test. The extended screen compared External v1 against all 523 unique PlantDoc
rows (476 Train + 47 Test), using exact RGB fingerprints and 64-bit DCT pHash at
Hamming distance ≤ 4 under both orientation conventions. It found no exact or
threshold matches; minimum pHash distance was 16. Within-External v1 screening
also found no threshold matches. This screen does not cover PlantVillage or
ImageNet pretraining sources and does not establish physical-plant independence
or absence of transformed duplicates. External v3 has its own, broader screen
described in the README and its build protocol.

### Paired statistics and confidence denominators

For ResNet18 Geometric + Mixed versus the Lab baseline on External v1, both loaders
give 9 images correct for both, 24 correct only for Mixed, 10 correct only for the
baseline and 19 wrong for both. The exact McNemar p-value is 0.0243065, using the
34 discordant images. This is the **unadjusted** comparison; the README reports
the Holm-adjusted family and the source-stratified interpretation. The equality
of this pair's correctness table does not make the other model pairs invariant
to decoding.

For a confidence threshold of 0.90, distinguish the share of errors that are
high-confidence from the error rate among high-confidence predictions:

| Loader and model | High-confidence errors / all errors | High-confidence errors / high-confidence predictions |
| --- | --- | --- |
| Canonical ResNet Lab | 27/43 = 62.8% | 27/38 = 71.1% |
| Earlier ResNet Lab | 26/43 = 60.5% | 26/37 = 70.3% |
| Canonical ResNet Mixed | 0/29 = 0% | 0/5 = 0% |
| Earlier ResNet Mixed | 0/29 = 0% | 0/7 = 0% |

Maximum softmax is not a calibrated probability of correctness. Fewer
high-confidence errors alone does not establish calibration.

## Inference-view sensitivity protocol

[Notebook 14](../notebooks/14_inference_view_sensitivity.ipynb) and
[`src/evaluate_inference_view_sensitivity.py`](../src/evaluate_inference_view_sensitivity.py)
compare four frozen-checkpoint strategies:

| View | Image preparation and aggregation |
| --- | --- |
| Full scene | Architecture-specific standard resize, center crop and normalization |
| Center 0.70 / 0.50 | Multiply source width and height by the fraction, round with a minimum of 16 pixels, take an integer-centered crop, then apply the standard transform |
| Five-crop | Bicubic resize to a square 448×448 canvas; take four corner and one center 224×224 crops; average five float32 softmax vectors, then take argmax |

Five-crop boxes are `(0,0,224,224)`, `(224,0,448,224)`, `(0,224,224,448)`,
`(224,224,448,448)` and `(112,112,336,336)`, with right/bottom exclusive.
Every model input remains 224×224. The square canvas changes non-square aspect
ratios; cropping and averaging jointly change coverage, object scale and
aggregation. They do not isolate lesion resolution or establish a benefit from
true 448×448 model inputs. Notebook 13's human-reviewed Healthy parent/crop study
is a separate population and intervention.

The historical reconciliation reproduced all 32 saved model/partition/view
accuracy, macro-F1 and Bacterial Spot count summaries to their saved precision.
Some five-crop mean class probabilities differed by up to 0.000423852. The cause
remains unresolved because original view-level probabilities, checkpoint hashes
and complete environment metadata were not recorded. Matching class counts
does not establish bitwise reproduction. These comparisons are exploratory:
External v1 outcomes were already known when the policies were compared, and
no policy was selected for a new final test.

### Detailed local reconciliation evidence

The optional local evidence directory
`outputs/research_integration/20261126_reconciliation/` contains
`image_identity.csv`, `extended_duplicate_screen.csv`, `metric_reconciliation.csv`,
`prediction_disagreements.csv`, `probability_reproduction.csv`,
`paired_statistics.csv`, `confidence_denominators.csv` and
`resolution_probability_residuals.csv`. It also preserves the source exports and
the `inference/` predictions, transforms, pixel/checkpoint/cache hashes and view
geometry. These files are ignored local dependencies, not a fresh-clone bundle.
`src/reconcile_research_results.py` checks those ID-aligned saved predictions;
it does not train a model. Access requirements and commands are in the
[workflow](workflow.md#external-v1-and-inference-view-reconciliation).
