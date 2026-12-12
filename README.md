# Frozen DINOv2 + EfficientNet-B0 fusion for retinal OCT classification

Code and results for the preliminary paper *Evaluating DINOv2 and EfficientNet-B0 Feature Fusion for Retinal OCT Classification*
(N. Kairatbekkyzy, M. Ryspayeva, Astana IT University).

We compare four models on four-class OCT2017 (CNV, DME, drusen, normal; Mendeley Data version 3) under a patient-level protocol:

| ID | Model |
|---|---|
| B2 | frozen DINOv2 ViT-S/14 + linear classifier |
| B1 | fine-tuned EfficientNet-B0 + linear classifier |
| Hybrid A | EfficientNet-B0 + DINOv2 features, concatenation + MLP |
| Hybrid B | EfficientNet-B0 + DINOv2 features, gated fusion + MLP |

## Results (mean ± SD over 3 seeds)

| Model | Validation macro-F1 | Test macro-F1 | Test balanced acc. (= acc.) |
|---|---|---|---|
| B2 | 0.822 ± 0.001 | 0.922 ± 0.001 | 0.923 |
| B1 | 0.947 ± 0.002 | 0.970 ± 0.013 | 0.970 |
| Hybrid A | 0.947 ± 0.002 | 0.963 ± 0.008 | 0.963 |
| Hybrid B | 0.944 ± 0.002 | 0.960 ± 0.008 | 0.960 |
| Hybrid B, fixed gate 0.5 (post-hoc ablation) | 0.946 ± 0.002 | 0.962 ± 0.012 | 0.962 |

Neither hybrid improved the mean test macro-F1 over EfficientNet-B0 alone (0.970, against 0.963 and 0.960). In the post-hoc ablation, the fixed gate gave a similar mean (0.962) to the learned gate (0.960).

Inference time per image on a T4 (mixed precision, random 224×224 input, no data loading):

| Model | Batch size 1 | Batch size 64 |
|---|---|---|
| B2 | 7.0 ms | 1.4 ms |
| B1 | 9.3 ms | 0.76 ms |
| Hybrid A | 16.3 ms | 2.25 ms |
| Hybrid B | 16.4 ms | 2.2 ms |

Post-hoc complementarity check (saved checkpoints, seeds 0, 1, 2; no setting changed): of the images misclassified by B1, frozen DINOv2 (B2) classified correctly
25 of 37, 24 of 38 and 10 of 15 on the test set (63–68%), and 125–152 of 323–345 on the validation set (39–45%). The share of images with at least one correct
prediction among B1 and B2 is 0.986–0.995 on test (B1 alone 0.962–0.985); this is an upper bound, not an achievable accuracy.

The test set (1,000 images, 250 per class) was evaluated once per run with the best-validation checkpoint, after all settings were fixed.
These are preliminary results (three seeds, one dataset); see the paper for the limitations.

## Protocol

- Data: OCT2017 version 3, official train/test folders. The test set is unchanged.
- Validation set: one fold of a 10-fold `StratifiedGroupKFold` on the training images, grouped by patient ID, split seed 42
  (96,011 training images from 4,312 patients; 12,298 validation images from 473 patients). `index_split.csv` lists the subset of every image.
- Preprocessing: 8-bit grayscale, 224×224 (bilinear), repeated to 3 channels, ImageNet normalisation.
- Training: class-weighted cross-entropy, AdamW (weight decay 1e-4), learning rate 1e-3 for new layers and 1e-4 for EfficientNet-B0, mixed precision,
  5 epochs (batch 128) for B1 and the hybrids, 30 epochs (batch 2048) for B2; DINOv2 features are cached from non-augmented images.
- Model selection: best validation macro-F1 epoch. Seeds 0, 1, 2.
- Hardware: one NVIDIA T4 (Kaggle).

## Files

| File | Content |
|---|---|
| `oct_pipeline.py` | Whole pipeline as `# %%` blocks: index and split, image cache, DINOv2 features, models, training, test evaluation, gate ablation, latency, complementarity check |
| `dataset_audit.py` | Dataset audit (patients, image sizes, pixel statistics, perceptual-hash near-duplicates) |
| `index_split.csv` | Patient-level split: path, label, patient ID, subset (train / val / test) |
| `runs/` | One JSON per run: configuration, validation metrics and history, training time, peak GPU memory |
| `test_results.json` | Test metrics and confusion matrices of the 12 main runs |
| `dataset_audit.json` | Output of `dataset_audit.py` |
| `complementarity.json`, `predictions.npz` | Post-hoc check of how often B2 is correct where B1 is wrong; predicted labels of all 12 main runs on the test and validation sets (block 13) |
| `latency.json`, `test_results_ablation.json` | Latency and fixed-gate ablation (added after the main test evaluation; the ablation is post-hoc) |

Model checkpoints (about 210 MB) are not included in the repository.

## Reproduce (Kaggle)

1. Create a notebook with a GPU (T4) and add the OCT2017 version 3 dataset as input. Internet must be on (ImageNet weights, DINOv2 from `torch.hub`).
2. Paste `oct_pipeline.py`, set the flags at the end (`RUN_TEST`, `RUN_ABLATION`, `RUN_LATENCY`, `RUN_COMPLEMENT`) and run it. The first run builds the image cache (about 3 to 15 minutes)
   and the DINOv2 features; finished runs are skipped on re-runs.
3. Long runs are best done with *Save & Run All (Commit)*: interactive sessions stop after about 40 minutes of inactivity and lose `/kaggle/working`.

Python 3, PyTorch, torchvision, scikit-learn, pandas, NumPy, Pillow (SciPy for the audit).

## Data and licence

OCT2017 is not redistributed here: Kermany, Zhang and Goldbaum, *Large dataset of labeled optical coherence tomography (OCT) and chest X-ray images*,
Mendeley Data, version 3, 2018, doi:10.17632/rscbjbr9sj.3 (CC BY 4.0). The original article is Kermany et al., *Cell* 172(5):1122–1131, 2018.
Code licence: MIT (see the `LICENSE` file).

## Notes

- The patient-level check is by patient ID only; near-duplicates and several IDs for one patient cannot be excluded (see the audit and the paper).
- In the files we used (downloaded from Mendeley Data and uploaded to Kaggle) the training folder has 108,309 images from 4,785 patient IDs and the test folder 1,000 images from 635 IDs; the original article reports 108,312 images and 4,686 / 633 patients.
- Not a medical device; no clinical evidence.
