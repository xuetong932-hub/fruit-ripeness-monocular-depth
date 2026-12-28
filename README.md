# Monocular Relative Depth for Binary Fruit Ripeness Classification Under Grouped and Leave-One-Fruit-Out Evaluation

Code and results for the paper

> T. Xue, Y. Wang, J. Li and W. W. Goh, "Monocular Relative Depth for Binary Fruit Ripeness Classification Under Grouped and Leave-One-Fruit-Out Evaluation," *IEEE Access* (under review), 2026.

The study tests whether relative depth maps from a monocular depth estimator (Depth Anything V2) improve ripe/unripe classification of five fruits, either by segmenting the fruit or by adding 13 geometric features. The main results use the **cleaned data**: 20,862 images, i.e. the 21,952 published images without the 1,090 images whose copies carry the opposite label (`outputs/extra/leakage/label_conflict_images.csv`).

## Main findings (current version of the paper)

Random forest, weighted F1, near-duplicates kept in one fold; one point is 0.01.

- **Geometric depth features:** adding them to the depth-assisted mask changed the pooled score by −0.34 points (90% CI −0.67 to 0.00), within the ±1-point equivalence margin.
- **Depth-assisted versus greyscale mask:** −0.24 points (−1.59 to 1.11); neither a difference nor equivalence was shown. The fruits differ: depth helps for papaya, the greyscale mask for banana.
- **Fine-tuned networks:** adding depth to EfficientNet-B0 gave no consistent gain in five seeds and three fusion strategies.
- **Fruit species held out:** 0.564 for whole images, 0.715 for greyscale masks and 0.740 for depth-assisted masks (mean of five fruits). The mix of image sources changes as well, and mango and papaya share one collection, so species and acquisition effects cannot be separated.
- **Random versus grouped splits:** random splits scored 4.1 points higher for the random forest and 2.2 for EfficientNet-B0. Part of the gap comes from uneven folds: with folds balanced by fruit and class it is 3.0 points for the random forest.

The models predict the labels supplied with the images, not physiological ripeness. Results and table numbers of the first version are in [First version](#first-version-published-data); they do not match the current paper.

## Tables and figures of the current paper

"Colour mask" in the code and in the result files is the **greyscale mask** of the paper; `mask` is the depth-assisted mask and `mask3d` the same mask with the 3D features. All output paths are inside `outputs/`. Figures are written to `outputs/revision2/figures/` and are not stored.

| Paper | Command | Result files |
|---|---|---|
| Table I (published data) | `python export_folds.py` | `folds.csv` |
| Label conflicts (III-A) | – (list of removed images) | `extra/leakage/label_conflict_images.csv`, `extra/leakage/label_conflicts.csv` |
| Fig. 1 | `python revision4_fig1.py` | – |
| Fig. 2 | `python make_figures.py --pick durian=306.jpg --pick mango=1515.jpg --pick papaya=1768.jpg --out outputs/revision2/figures/fig2_examples.png` | – |
| Table III, threshold checks (IV-A) | `python revision2_cleaned_robustness.py masksens`, `python revision2_threshold_tuning.py feats`, then `tune` | `revision2/cleaned_extra/masksens/`, `revision2/thrtune/` |
| Table IV | `python export_folds.py` | `folds.csv` (column `group`) |
| Fig. 3, grouping thresholds (IV-B) | `python revision2_experiments.py leakclean`, `python revision2_cleaned_robustness.py sweep`, `python revision4_capped2.py`, `python revision2_figures.py` | `revision2/leakclean/`, `revision2/cleaned_extra/threshold/`, `revision4/capped_copy_safe.csv` |
| Tables V–VII, Figs. 4–5 | `python revision2_experiments.py cleaned`, `python revision2_figures.py` | `revision2/cleaned/summary.csv`, `revision2/cleaned/per_fold.csv` |
| Fig. 6 | `python revision2_experiments.py leakclean`, `python revision2_figures.py` | `revision2/leakclean/anova.csv` |
| Colour and label checks (IV-E) | `python revision2_label_bias.py`, `python revision2_banana_days.py <folder of the banana series>` | `revision2/labelbias/`, `revision2/banana_days/` |
| Table VIII | `python revision2_experiments.py cleaned`, `python revision4_audit.py stats` | `revision2/cleaned/repeated_per_fold.csv`, `revision2/cleaned/pairwise.csv` |
| Fig. 7 | `python revision2_fig7.py`, `python revision5_checks.py groups` | `revision2/leakclean/dl_leakage_like_for_like.csv`, `revision5/groups.csv` |
| Table IX, Figs. 8–9 | `python revision2_pooled.py`, `python revision2_pooled_dl.py`, `python revision2_dl_figures.py --cache outputs/dl_cache comparison per_fruit`, `python revision2_latency.py` | `revision2/cleaned/pooled_hc.csv`, `revision2/dl_clean/`, `revision2/latency/`, `dl/*_clean/` |
| Seeds and fusion (IV-H) | `python revision2_seeds_analysis.py`, `python revision4_audit.py fusion`, `python revision5_checks.py fusion` | `revision2/seeds/`, `revision4/fusion_fold_seed.csv`, `revision5/fusion.csv` |
| Mask validation, background (IV-I) | `python external_mask_validation.py`, `python revision2_experiments.py annotol`, `python revision2_experiments.py bgclean`, `python revision4_audit.py background` | `extra/external_masks/`, `revision2/annotol/`, `revision2/bgclean/`, `revision4/background_*.csv` |
| Fig. 10, attention (IV-J) | `python cam_mask_analysis.py --cache outputs/dl_cache --suffix _clean`, `python cam_clean_stats.py`, `python revision5_checks.py cam`, `python revision2_dl_figures.py --cache outputs/dl_cache gradcam` | `revision2/cam_clean/`, `revision4/cam_*.csv`, `revision5/cam_*.csv` |
| Table X and its intervals | `python revision2_experiments.py lofo`, `python revision2_lofo_dl.py`, `python revision5_checks.py lofo` | `revision2/lofo/` (scores), `revision5/lofo.csv` (**confidence intervals used in the paper**) |
| Table XI | `python revision2_plan_checks.py rescore` | `revision2/plan_checks/rescore_rf.csv`, `dl/` |
| Folds and counts (Supplementary S7) | `python revision4_audit.py folds`, `python revision5_checks.py cleaned banana` | `revision4/folds_*.csv`, `revision5/cleaned.csv`, `revision5/banana.csv` |
| SAM boxes and inverted masks (S14) | `python revision5_checks.py boxes`, `python revision4_sam_inverted.py`, `python revision4_sam_fix.py` | `revision5/boxes.csv`, `revision4/sam_*.csv` |
| Origin of the durian images, external durian test (S15) | `python revision6_durian.py feats <zip>`, `python revision6_durian.py external`, `python revision6_durian.py eye` | `revision6/` |
| Folds balanced by fruit and class (S7m) | `python revision7_fruit_strata.py` | `revision7/` |

### Order of commands for the cleaned data

1. Set up the environment and the data ([Data](#data), [Setup](#setup)).
2. `python export_folds.py` writes the groups and folds. The folds are drawn on the 21,952 published images; the conflicting images are then left out, so the cleaned and the published data share the same folds.
3. `python extra_experiments.py handcrafted`, `python extra_experiments.py dinov2` and `python extra_experiments.py sammask` write the feature caches that the later scripts need (`outputs/feature_cache/`, `outputs/extra/*/*.npz`; not stored here).
4. `python revision2_experiments.py colourmask`, then `cleaned`, `leakclean`, `lofo` and `bgclean`.
5. Networks: the notebooks `kaggle_dl/nb_rev*/` train them with `--exclude label_conflict_images.csv`. The predictions are already in `outputs/dl/*_clean*/`, so this step can be skipped.
6. The remaining rows of the table above, in any order.

`revision5_checks.py` with `lofo`, `fusion`, `durian`, `groups` and `cleaned`, and `revision4_audit.py fusion`, need only files in this repository, not the images.

### Details that are easy to miss

- **Intervals for held-out fruits:** the paper uses `outputs/revision5/lofo.csv` (2,000 resamples, the same for all methods). The older files `outputs/revision2/lofo/bootstrap.csv` and `lofo_dl_diffs.csv` come from separate resampling runs, so their limits can differ slightly; the differences themselves are the same.
- **SAM masks:** Grounding DINO is prompted with the known fruit name. Up to ten boxes with the highest scores are kept, and their SAM 2.1 masks are merged. 607 of the 20,862 images have no box and use the full frame; 2,571 have several boxes.
- **SAM masks that select the background:** an automatic screening flags 290 images (246 guava, 40 papaya, 4 mango). The masks are published as generated; `outputs/revision4/sam_fixed_results.csv` shows the effect of correcting them.
- **YOLO26s-cls:** HSV jitter, automatic augmentation and random erasing are switched off.
- **Grad-CAM:** maps and network weights are not stored; the per-image measures are in `outputs/revision2/cam_clean/per_image.csv.gz`.

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | Feature extraction (29 colour/texture/shape + 13 depth features), classifiers, the main ablation (`--ablation --cv 5 --group-split`) |
| `depth_utils.py` | Depth-map I/O, Depth Anything V2 wrapper, depth-and-colour foreground mask |
| `data_preparation/generate_depth.py` | Batch depth estimation for the whole dataset |
| `data_preparation/assemble_from_kaggle.py` | Puts the downloaded Kaggle datasets into the expected folder layout |
| `export_folds.py` | Near-duplicate groups and grouped 5-fold assignment → `outputs/folds.csv` |
| `extra_experiments.py` | Robustness and diagnostic experiments, and the feature caches |
| `revision2_*.py` | Greyscale mask, cleaned-data analyses, thresholds, background control, held-out fruits, label checks, seeds, figures |
| `revision3_*.py` | Second training recipe; external checks with sensor depth (Fuji apples, oil palm) |
| `revision4_*.py`, `revision5_checks.py` | Fold tables, residual fruit in the background, copy-safe grouping, inverted SAM masks; intervals, fold-mean tests and counts |
| `dl_baselines.py` | Fine-tuned networks (EfficientNet-B0, ConvNeXt-Tiny, YOLO26s-cls, RGB-D) and zero-shot Grounding DINO + SAM 2.1 masks |
| `make_kaggle_dl.py`, `kaggle_dl/` | The Kaggle notebooks used to train the networks (one T4 GPU) |
| `aggregate_results.py` | Cross-model statistics: bootstrap CIs, Friedman/Nemenyi, paired tests |
| `calibration_analysis.py` | ECE, Brier score, confusion matrices |
| `cam_mask_analysis.py` | Grad-CAM energy and pointing game inside the fruit masks |
| `external_mask_validation.py` | Both masks against the manual masks of FruitSeg30 |
| `mask_annotation.py` | Browser annotation tool and scoring against our manual papaya and durian masks |
| `make_figures.py`, `restyle_original_figures.py`, `make_revision_figures.py` | Fig. 2 of the paper; the other two draw the figures of the first version |
| `UI.py`, `test.py` | Tkinter GUI with 3D view, and a test script for saved models |
| `outputs/` | All result tables of the paper (see [Included results](#included-results)) |

## Data

The images are **not** included in this repository. They are published, with the depth maps used in the paper, as ten Kaggle datasets (CC BY 4.0):

| Fruit | RGB images | Depth maps |
|---|---|---|
| Banana | [banana-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/banana-ripeness-rgb) | [banana-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/banana-ripeness-depth) |
| Durian | [durian-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/durian-ripeness-rgb) | [durian-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/durian-ripeness-depth) |
| Guava | [guava-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/guava-ripeness-rgb) | [guava-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/guava-ripeness-depth) |
| Mango | [mango-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/mango-ripeness-rgb) | [mango-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/mango-ripeness-depth) |
| Papaya | [papaya-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/papaya-ripeness-rgb) | [papaya-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/papaya-ripeness-depth) |

The folds are in [fruit-ripeness-cv-folds](https://www.kaggle.com/datasets/xuetong111/fruit-ripeness-cv-folds) and in `outputs/folds.csv`.

The images come from these public collections. Their licences apply, so please cite them:

- [BananaID](https://data.mendeley.com/datasets/h6n5srjjyw/1)
- [Durian Thesis](https://universe.roboflow.com/carl-bwzge/durian-thesis), versions 3 and 2 (version 2 also on Kaggle as [DurianDB](https://www.kaggle.com/datasets/vohoangtu/duriandb))
- the [Guava Fruit Dataset](https://data.mendeley.com/datasets/w3fg8jjmzr/1)
- the [Mango Shelf-Life Dataset](https://data.mendeley.com/datasets/rk4mm635rn/1)
- [Papaya-maturity v15](https://universe.roboflow.com/academy-workspace/papaya-maturity-lvicf)
- the [Fruit Image Dataset: 22 Classes](https://www.kaggle.com/datasets/mdsagorahmed/fruit-image-dataset-22-classes)

The class mappings are described in the paper (Section III-A) and on each Kaggle page.

For the external durian test, download [durian-soure-ripeness](https://www.kaggle.com/datasets/ntmduyn/durian-soure-ripeness), a copy of the Roboflow project [durian-ripeness v3](https://universe.roboflow.com/new-workspace-7qbtz/durian-ripeness-pe5jb) (CC BY 4.0). `outputs/revision6/external_index.csv` lists the images that were used.

For the external mask validation, download [FruitSeg30](https://doi.org/10.17632/vkht8pfsp3) (Shamrat et al., *Data in Brief* 56, 2024). Place its Banana, Guava and Mango_* classes in `outputs/external/fruitseg30/<class>/{Images,Mask}`.

## Setup

```bash
pip install -r requirements.txt          # Python 3.10+; the paper used Python 3.14
pip install kaggle                       # only for downloading the data
for f in banana durian guava mango papaya; do
  kaggle datasets download -d xuetong111/$f-ripeness-rgb   --unzip -p downloads/$f-rgb
  kaggle datasets download -d xuetong111/$f-ripeness-depth --unzip -p downloads/$f-depth
done
python data_preparation/assemble_from_kaggle.py --rgb "downloads/*-rgb" --depth "downloads/*-depth"
```

This gives `data_preparation/dataset/Ripe & Unripe Fruits/<class>/` and `data_preparation/dataset_depth/<class>/`. Alternatively, recompute the depth maps with `python data_preparation/generate_depth.py --input-size 364`; this takes about 3.5 h on a 2 GB laptop GPU.

## Networks on Kaggle

1. Run `python make_kaggle_dl.py`. It rebuilds `kaggle_dl/fruit-ripeness-cv-folds/` with `folds.csv` and `dl_baselines.py`.
2. Upload that dataset.
3. Push a notebook, e.g. `kaggle kernels push -p kaggle_dl/nb_effnet`. Each notebook needs a GPU and internet access.
4. Unzip the `results/<model>/` folders from the notebook output into `outputs/dl/`.

`kernel-metadata.json` uses the account `xuetong111`; change the `id` to your own account.

## Included results

- `outputs/folds.csv`: groups and folds of all 21,952 images.
- `outputs/revision2/` to `outputs/revision7/`: result tables of the current paper.
- `outputs/extra/`: experiments on the published data, with out-of-fold predictions, and the list of removed images.
- `outputs/dl/<model>/`: per-fold metrics, training histories and out-of-fold predictions; names with `_clean` belong to the cleaned data. `outputs/dl/sam/` holds the SAM masks (bit-packed, 160 × 160).
- `outputs/annotation/`: manual papaya and durian masks (polygons in normalised coordinates, 99 images) and their scores.
- `outputs/ablation*/`: per-fold results of the first version.

Not included, because they are large or belong to others: feature caches, network weights, Grad-CAM maps, figures and the external image collections.

## First version (published data)

These commands and numbers belong to the first version of the paper, on all 21,952 published images. **The table and figure numbers in this section are those of the first version.** Its findings (F1 of 0.55 against 0.73 for held-out fruits, random splits 3.4–4.3 points higher) are replaced by the ones at the top.

All scripts are run from the repository root. The first run extracts and caches the features in `outputs/feature_cache/`.

| Paper | Command |
|---|---|
| Main ablation, Tables V–VII, Figs. 4–5 | `python app.py --ablation --cv 5 --group-split --k 100 --no-plots --out-dir outputs/ablation_cv5_k100` |
| Single-split results, Table VIII | `python app.py --ablation --group-split --out-dir outputs/ablation` (15 features) and `... --k 100 --out-dir outputs/ablation_k100` |
| Folds for all other models | `python export_folds.py --check outputs/ablation_cv5_k100` |
| Full metrics, hand-crafted models | `python extra_experiments.py handcrafted` |
| Repeated 5 × 5 CV, Table IX | `python extra_experiments.py repeated` |
| Nested tuning | `python extra_experiments.py tuned` |
| Near-duplicate threshold | `python extra_experiments.py threshold` |
| Feature overlap / single-feature AUC | `python extra_experiments.py kde` |
| Background-only control | `python extra_experiments.py background` |
| Depth fine-scale detail | `python extra_experiments.py depthfreq` |
| DINOv2 features | `python extra_experiments.py dinov2` |
| Zero-shot SAM masks | `python dl_baselines.py sam` (or Kaggle notebook `nb_sam`) |
| Features inside SAM masks | `python extra_experiments.py sammask` |
| Cross-source tests, Table XI | `python extra_experiments.py loso` |
| Depth-model size, Table XII | `python extra_experiments.py depthsize` |
| CPU latency, Fig. 10 | `python extra_experiments.py efficiency` |
| Reference networks | Kaggle notebooks in `kaggle_dl/` (see above), or locally `python dl_baselines.py prep` then `python dl_baselines.py train --model efficientnet_b0 [--input rgbd] [--split random\|lofo] [--seed 1]` and `python dl_baselines.py yolo` |
| Cross-model comparison, Table X, Figs. 8–9 | `python aggregate_results.py` |
| Calibration, Fig. 13 | `python calibration_analysis.py` |
| Grad-CAM analysis, Fig. 12 | `python cam_mask_analysis.py --cache outputs/dl_cache` |
| External mask validation | `python external_mask_validation.py` |
| Manual papaya/durian masks | `python mask_annotation.py eval outputs/annotation/annotations.json` (`make` rebuilds the annotation page) |
| Figures | `python make_figures.py`, `python restyle_original_figures.py`, `python make_revision_figures.py --cache outputs/dl_cache` |

## Licence

The code is released under the MIT licence. The result files and the manual masks are released under CC BY 4.0 (see `LICENSE`).

## Citation

See `CITATION.cff`. Please also cite the original image collections listed above.
