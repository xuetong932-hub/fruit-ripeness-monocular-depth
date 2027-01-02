# Monocular Relative Depth for Binary Fruit Ripeness Classification Under Grouped and Leave-One-Fruit-Out Evaluation

Code and results for the paper

> T. Xue, Y. Wang, J. Li and W. W. Goh, "Monocular Relative Depth for Binary Fruit Ripeness Classification Under Grouped and Leave-One-Fruit-Out Evaluation," *IEEE Access* (under review), 2026.

The study tests whether relative depth maps from a monocular depth estimator (Depth Anything V2) improve ripe/unripe classification of five fruits, either by segmenting the fruit or by adding 13 geometric features. The main results use the **cleaned data**: 20,862 images, i.e. the 21,952 published images without the 1,090 images whose copies carry the opposite label (`outputs/extra/leakage/label_conflict_images.csv`).

## Reproduce the results

```bash
git clone https://github.com/xuetong932-hub/fruit-ripeness-monocular-depth && cd fruit-ripeness-monocular-depth
pip install -r requirements-exact.txt    # the versions used for the paper (Python 3.14); requirements.txt gives minimum versions
python download_data.py                  # images and depth maps from Kaggle (no account needed, about 10 GB)
python data_preparation/assemble_from_kaggle.py --rgb "downloads/*-rgb" --depth "downloads/*-depth"

python reproduce.py data                                   # checks the download (SHA-256 of 43,904 files)
python reproduce.py features groups --jobs 24 --parallel 5 # features, label conflicts, groups and folds
python reproduce.py main --jobs 20 --parallel 6            # all random-forest and classifier experiments
python reproduce.py networks                               # statistics of the networks from the stored predictions
python reproduce.py attention                              # statistics of the attention maps
python reproduce.py compare                                # compares every table with the published one
```

`python reproduce.py all` runs all steps in this order. Steps can also be run alone: groups, folds and network predictions are stored in `outputs/`; the features are not, and `main` computes them first if they are missing. `compare` writes `reproduce_report.csv` with the largest difference in every table. The published tables are kept in `outputs_published/`, which is created at the first start. `--jobs` is the number of processes per experiment and `--parallel` the number of experiments at the same time; choose them to suit your computer (each process needs about 1 GB of memory). On a server with 25 CPU cores, the complete run took about 1.5 h: `features` 25 min, `main` 55 min, the other steps a few minutes.

**What needs more than this**

- `python reproduce.py attention` starts from the Grad-CAM maps if they are in `outputs/dl/` (see [Networks](#networks)) and otherwise from the stored values per image.
- **Other computers:** the random-forest tables were identical on Windows and Linux, apart from a few values that differed by less than 0.0003 in F1. The other classifiers depend on the numerical libraries; their F1 scores per fold differed by up to 0.0023. In a complete run on Linux from a fresh download of this repository, 122 tables were computed again: 105 were identical (one of them, a table of default scores, was replaced with the result of this run), 9 differed by less than 0.005, and 6 are records of the first version that `compare` leaves out. The other two hold predicted probabilities per image and are reported as DIFFERENT: 64 of 458,964 decisions changed in `oof_pooled.csv.gz`, none of them of a random forest, and none in `revision2/lofo/oof.csv.gz`.
- **Network training** needs a GPU and is not repeatable bit by bit. The predictions of every trained network are in `outputs/dl/`; `revision8_verify_networks.py` computes them again from the published weights.
- **DINOv2 features and SAM masks** are stored (`outputs/extra/dinov2/`, `outputs/dl/sam/`). They can be computed again with `python extra_experiments.py dinov2` and `python dl_baselines.py sam`.
- **Manual masks** are stored in `outputs/annotation/`. The 100 images were drawn with the earlier perceptual-hash groups (`outputs/annotation/subset.csv`), so a new draw would select other images.
- **External data** belong to others and must be downloaded from their sources, see [External data](#external-data). The derived tables are stored, and `main` repeats the statistics of the external durian test, the banana storage series and the apples from the stored features.

## Main findings

Random forest, weighted F1, related photographs kept in one fold; one point is 0.01.

- **Geometric depth features:** adding them to the depth-assisted mask changed the pooled score by −0.04 points (90% CI −0.30 to 0.22), within the ±1-point equivalence margin. On fruit species that were absent from training they added 0.9 points (95% CI 0.6 to 1.3, mean of 20 forests; 0.1 points with the single seed of Table X).
- **Depth-assisted mask:** equivalent to the whole image on average (+0.10 points, −0.46 to 0.66). This was not confirmed with a second set of durian labels or with larger groups of related photographs. The fruits differ: depth helps for papaya, the greyscale mask for banana.
- **Masks without depth:** a threshold on the colour saturation scored as high as the depth-assisted mask (0.921 against 0.918), the mask of a trained segmenter higher (0.931).
- **Fine-tuned networks:** adding depth to EfficientNet-B0 lowered the score by 1.1 points when mixed in the first layer and gave no significant gain when fused later (five seeds).
- **Fruit species held out:** 0.564 for whole images, 0.715 for greyscale masks, 0.703 and 0.698 for two colour masks and 0.740 for depth-assisted masks (mean of five fruits). The mix of image sources changes as well, and mango and papaya share one collection, so species and acquisition effects cannot be separated.
- **Networks on held-out species** (mean of three seeds): 0.766 for ConvNeXt-Tiny, 0.711 for EfficientNet-B0 and 0.668 with depth in the first layer. The results of single runs differ by up to 16 points for one fruit.
- **Random versus grouped splits:** random splits scored 4.3 points higher for the random forest and 2.9 for EfficientNet-B0.

The models predict the labels supplied with the images, not physiological ripeness.

## Groups

Related photographs should stay in one fold. Two images of one fruit are linked if they share at least 12 matched SIFT keypoints (and at least 20% of all matches) under one rotation, scale and shift, if their perceptual hashes are equal, if they were made from the same durian source photograph, or if they show the same banana according to the file names of BananaID. Connected images form a group.

An earlier version of this repository (up to commit `af32570`) grouped images by perceptual hash alone (dHash distance of at most 6). This left 78% of the cleaned images with a related photograph in another fold, so its folds and scores should not be used. `outputs/revision8/threshold.csv` shows how the groups depend on the matching limit; 3 million comparisons between different fruits gave no match at a limit of 10 or more.

**The groups are not complete.** A second matching with more sensitive settings (`revision8_residual.py match`, CPU, about one hour) compared every durian, guava, mango and papaya image with its five most similar images in other folds. It found a photograph of the same fruit or scene for 3,760 of the 20,862 cleaned images (18%; half of the mangoes). The pairs are listed in `outputs/revision8/residual/`; pairs with 12 or more agreeing matches count. After the related training images had been removed, the pooled scores of the random forests differed by less than 0.3 points from a control in which as many random images were removed (models for single fruits: by at most 1.2 points). The six networks were trained again in the same way with two seeds each, and their mean scores differed from the control by less than 0.2 points (`networks_retrained_summary.csv`). A stricter test left out the whole groups of the related images (18% of the training images; `revision9_checks.py groups`). The masked feature sets again changed by less than 0.3 points, but the whole image lost 1.5 points, mainly in the fold with the largest group: 267 of its ripe mangoes lie on a green table, and the whole-image model classifies all of them as unripe when almost no training image shows a mango on this table (`outputs/revision9/groups_*.csv`). The equivalence of the depth mask and the whole image therefore applies to the training data as collected. If you build your own split, keep these pairs together as well.

**One photograph is filed under two fruits.** `ripe mango/149.jpg` and `ripe papaya/442.jpg` are the same file (it shows mangoes) and lie in different folds, because groups are formed within one fruit. Leaving out both changed the pooled scores of the random forests by up to 0.3 points, and leaving out two random images by up to 0.2 points, so the photograph has little effect of its own (`revision9_checks.py pair pair_control`); a comparison of images across fruits found no other photograph of this kind (`revision9_checks.py crossfruit`).

To repeat the matching itself (GPU with PyTorch, about 35 min on an RTX 5090 D): `python revision8_allpairs.py durian guava mango papaya control --images downloads --folds outputs/folds.csv --out outputs/revision8/allpairs`.

## Tables and figures

"Colour mask" in the code and in the result files is the **greyscale mask** of the paper; `mask` is the depth-assisted mask and `mask3d` the same mask with the 3D features. Result files are inside `outputs/`. Figures are written to `outputs/revision2/figures/`. The step in the second column is the one of `reproduce.py` that computes the numbers.

| Paper | Step | Scripts | Result files |
|---|---|---|---|
| Tables I, IV; label conflicts; groups | `groups` | `revision8_tables.py conflicts`, `revision8_groups.py` | `folds.csv`, `extra/leakage/label_conflict_images.csv`, `revision8/` |
| Fig. 1, Fig. 2 | – | `revision4_fig1.py`, `make_figures.py --pick durian=306.jpg --pick mango=1515.jpg --pick papaya=1768.jpg --out outputs/revision2/figures/fig2_examples.png` | – |
| Table III; mask from depth alone (IV-F, S8c–S8e) | `features`, `main` | `revision10_checks.py depth_features`, `depth_only`, `masks` | `revision10/depth_only_*` |
| Threshold checks (IV-A, S8a–S8b, S11n–S11p) | `main` | `revision2_cleaned_robustness.py masksens`, `revision2_threshold_tuning.py` | `revision2/cleaned_extra/masksens/`, `revision2/thrtune/` |
| Whole related groups left out; one photograph under two fruits (IV-B, S7s–S7u) | `main`, `networks` | `revision9_checks.py groups`, `pair`, `pair_control`, `crossfruit` (optional, needs the images) | `revision9/` |
| Fig. S1 | – | `make_revision_figures.py --cache <cache> masks` | – |
| Supplementary Sections S1–S6 | `main`, `networks` | `external_mask_validation.py`, `revision2_cleaned_robustness.py depthsize`, `extra_experiments.py loso`, `revision9_supplement.py` | `annotation/`, `extra/external_masks/`, `extra/loso/`, `revision9/` |
| Related images that the groups miss (IV-B, S7m–S7r) | `main`, `networks` | `revision8_residual.py match` (optional), `related`, `purge`, `networks`, `droplists`, `retrained` | `revision8/residual/` |
| Test images without a related photograph (IV-B, S7v–S7x) | `main` | `revision10_checks.py unrelated` | `revision10/unrelated_*.csv` |
| Durian images with the labels of their source (IV-F, IV-L, S15e–S15f) | `main` | `revision10_checks.py source_labels` | `revision10/source_labels_*.csv` |
| Published and source labels on identical durian images and folds (IV-F, IV-L, S15e, S15g, S15h) | `main` | `revision11_checks.py fit tables` | `revision11/same_images_*.csv` |
| Held-out fruits and external durian test with 20 seeds of the forest (IV-K, S11z, S11aa) | `main` | `revision12_checks.py held_out_seeds`, `external_seeds` | `revision12/held_out_seeds*`, `revision12/external_seeds.csv` |
| Other limits of the grouping rule; results without 166 remaining images (IV-F, IV-L, S7y–S7aa) | `main` | `revision12_checks.py limits`, `remaining` | `revision12/limits_*.csv`, `revision12/remaining_*.csv` |
| Limits of the search for label conflicts (III-A, S10c) | `main` | `revision12_checks.py conflicts --fruit <fruit>` (optional, needs the images), `conflict_table` | `revision12/conflict_*.csv` |
| Masks from colour (IV-F, IV-K, S8f–S8i) | `features`, `main` | `revision12_checks.py colour_features`, `colour_scores` | `revision12/colour_*` |
| Depth maps at an input size of 518 (IV-F, S9d–S9g) | `main` | `revision12_checks.py depth`, `depth_features` (both optional, see below), `depth_scores` | `revision12/depth518_*` |
| Fig. 3, hash limits (IV-B) | `main` | `revision2_experiments.py leakclean`, `revision2_cleaned_robustness.py sweep`; figure: `revision2_figures.py` | `revision2/leakclean/`, `revision2/cleaned_extra/threshold/` |
| Tables V–VIII, Figs. 4–6, Table S11y | `main` | `revision2_experiments.py cleaned`, `revision4_audit.py stats`; figures: `revision2_figures.py` | `revision2/cleaned/`, `revision2/leakclean/anova.csv` |
| Colour and label checks (IV-E) | `main` | `revision2_label_bias.py`, `revision2_banana_days.py`, `revision3_fuji_sensor.py` | `revision2/labelbias/`, `revision2/banana_days/`, `revision3/` |
| Detail in the depth maps (IV-E) | – | `revision2_experiments.py highres`, then `revision2_highres_nocap.py`; `revision3_palm_depth.py` (PyTorch) | `revision2/highres_nocap/`, `revision3/palm_depth/` |
| Checks of the statistics (IV-F), Table S11ab | `main` | `revision2_plan_checks.py`, `revision2_cleaned_robustness.py tuned depthsize` | `revision2/plan_checks/`, `revision2/cleaned_extra/` |
| Fig. 7 | `networks` | `revision2_fig7.py`, `revision5_checks.py groups` | `revision2/leakclean/dl_leakage_like_for_like.csv`, `revision5/groups.csv` |
| Table IX, Figs. 8–9 | `main`, `networks` | `revision2_pooled.py`, `revision2_pooled_dl.py`; figures: `revision2_dl_figures.py --cache <cache> comparison per_fruit`; CPU time: `revision2_latency.py` | `revision2/cleaned/pooled_hc.csv`, `revision2/dl_clean/`, `revision2/latency/` |
| Seeds and fusion (IV-H) | `networks`, `attention` | `revision2_seeds_analysis.py`, `revision4_audit.py fusion`, `revision5_checks.py fusion`, `revision3_recipe.py` | `revision2/seeds/`, `revision5/fusion.csv`, `revision3/recipe/` |
| Masks and background (IV-I) | `main` | `external_mask_validation.py`, `revision2_experiments.py annotol bgclean`, `revision4_audit.py background`, `revision4_sam_fix.py` | `extra/external_masks/`, `revision2/annotol/`, `revision2/bgclean/`, `revision4/` |
| Fig. 10, attention (IV-J) | `attention` | `cam_mask_analysis.py`, `cam_clean_stats.py`, `cam_plan_checks.py`, `revision5_checks.py cam` | `revision2/cam_clean/`, `revision4/cam_*.csv`, `revision5/cam_*.csv` |
| Table X | `main`, `networks` | `revision2_experiments.py lofo`, `revision2_lofo_dl.py`, `revision5_checks.py lofo`, `revision8_lofo_seeds.py` | `revision2/lofo/`, `revision5/lofo.csv`, `revision8/lofo_seeds.csv` |
| Held-out collection, external durian test (IV-K) | `main` | `extra_experiments.py loso`; `revision6_durian.py external` | `extra/loso/`, `revision6/` |
| Table XI | `main` | `revision2_plan_checks.py rescore` | `revision2/plan_checks/rescore_rf.csv`, `dl/` |
| Remaining opposite labels (V-F, S7i) | `networks` | `revision8_residual_conflicts.py` | `revision8/residual_conflicts.csv` |

### Details that are easy to miss

- **Intervals for held-out fruits:** the paper uses `outputs/revision5/lofo.csv` for the random forests and `outputs/revision8/lofo_seed_diffs.csv` for the networks. Other files come from separate resampling runs, so their limits can differ slightly.
- **SAM masks:** Grounding DINO is prompted with the known fruit name. Up to ten boxes with the highest scores are kept, and their SAM 2.1 masks are merged. 607 of the 20,862 images have no box and use the full frame; 2,571 have several boxes.
- **SAM masks that select the background:** an automatic screening flags 290 images (246 guava, 40 papaya, 4 mango). The masks are published as generated; `outputs/revision4/sam_fixed_results.csv` shows the effect of correcting them.
- **Depth maps at an input size of 518:** the maps are not published (they take about 7 h on a laptop GPU: `python revision12_checks.py depth`). The features computed from them are stored in `outputs/revision12/depth518_features.npz`, and `main` starts from these.
- **YOLO26s-cls:** HSV jitter, automatic augmentation and random erasing are switched off.

## Data

The images are **not** included in this repository. They are published, with the depth maps used in the paper, as ten Kaggle datasets (CC BY 4.0):

| Fruit | RGB images | Depth maps |
|---|---|---|
| Banana | [banana-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/banana-ripeness-rgb) | [banana-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/banana-ripeness-depth) |
| Durian | [durian-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/durian-ripeness-rgb) | [durian-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/durian-ripeness-depth) |
| Guava | [guava-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/guava-ripeness-rgb) | [guava-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/guava-ripeness-depth) |
| Mango | [mango-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/mango-ripeness-rgb) | [mango-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/mango-ripeness-depth) |
| Papaya | [papaya-ripeness-rgb](https://www.kaggle.com/datasets/xuetong111/papaya-ripeness-rgb) | [papaya-ripeness-depth](https://www.kaggle.com/datasets/xuetong111/papaya-ripeness-depth) |

The groups and folds are in `outputs/folds.csv`. `outputs/data_manifest.csv.gz` lists the SHA-256 value of all 43,904 files (21,952 images and 21,952 depth maps); `python reproduce.py data` compares the download with it.

Our banana images are 6,880 of the 7,000 augmented images of BananaID. The other 120 are augmented copies of half-ripe bananas; why they are missing is not recorded. Every original photograph of the collection is represented by its other copies (`outputs/revision8/banana_fruit_id.csv`).

The images come from these public collections. Their licences apply, so please cite them:

- [BananaID](https://data.mendeley.com/datasets/h6n5srjjyw/1)
- [Durian Thesis](https://universe.roboflow.com/carl-bwzge/durian-thesis), versions 3 and 2 (version 2 also on Kaggle as [DurianDB](https://www.kaggle.com/datasets/vohoangtu/duriandb))
- the [Guava Fruit Dataset](https://data.mendeley.com/datasets/w3fg8jjmzr/1)
- the [Mango Shelf-Life Dataset](https://data.mendeley.com/datasets/rk4mm635rn/1)
- [Papaya-maturity v15](https://universe.roboflow.com/academy-workspace/papaya-maturity-lvicf)
- the [Fruit Image Dataset: 22 Classes](https://www.kaggle.com/datasets/mdsagorahmed/fruit-image-dataset-22-classes)

The class mappings are described in the paper (Section III-A) and on each Kaggle page.

## External data

Five checks use images of other authors. The commands below repeat them from the original files; they need PyTorch and transformers (see `requirements-exact.txt`), and the models are downloaded on first use.

| Check in the paper | Data | Command |
|---|---|---|
| Banana storage series (IV-E) | [banana_ripening_dataset_day0_to_day7](https://data.mendeley.com/datasets/d5tczj7fs7/2) | `python revision2_banana_days.py <folder with Banana_ID_xxx/Day_k.jpg>` |
| Depth sensor, apples (IV-E, S13b) | [Fuji-Ripeness-and-Size](https://www.kaggle.com/datasets/zhukeyi1/fuji-ripeness-and-size-dataset), RealSense part | `python revision3_fuji_sensor.py <folder with train/val/test>` |
| Depth sensor, oil palm (IV-E, S13) | [oilpalm-ffb-dataset](https://doi.org/10.6084/m9.figshare.28574489), folder `ffb-localization` | `python revision3_palm_depth.py <ffb-localization folder>` with the environment variable `STRIDE=4` |
| Manual masks (IV-I, S1) | [FruitSeg30](https://doi.org/10.17632/vkht8pfsp3): the Banana, Guava and Mango_* classes in `outputs/external/fruitseg30/<class>/{Images,Mask}` | `python external_mask_validation.py` |
| External durian test (IV-K, S15) | [durian-soure-ripeness](https://www.kaggle.com/datasets/ntmduyn/durian-soure-ripeness), a copy of the Roboflow project [durian-ripeness v3](https://universe.roboflow.com/new-workspace-7qbtz/durian-ripeness-pe5jb) (CC BY 4.0); the images used are listed in `outputs/revision6/external_index.csv` | `python revision6_durian.py feats <zip>`, then `python revision6_durian.py external` |

The first two scripts reuse a stored `features.csv` in their output folder; delete it to start from the images.

## Networks

`outputs/dl/<model>/` holds the per-fold scores, training histories and out-of-fold predictions of all networks. Names ending in `_clean` belong to the cleaned data, `_lofo` to the held-out fruits, `_random` to the random split and `_seedN` to further training seeds. The trained weights and Grad-CAM maps are in the Kaggle dataset [fruit-ripeness-networks](https://www.kaggle.com/datasets/xuetong111/fruit-ripeness-networks) (about 10 GB).

```bash
python download_data.py networks                                         # weights and attention maps into outputs/dl
python dl_baselines.py prep --cache outputs/dl_cache --png               # images and depth maps at 256 x 256
python revision8_verify_networks.py --results outputs/dl --cache outputs/dl_cache   # predictions again from the weights
python dl_baselines.py train --model efficientnet_b0 --input rgb --exclude outputs/extra/leakage/label_conflict_images.csv --cache outputs/dl_cache
```

Options of the training command: `--model convnext_tiny`, `--input rgbd|depth`, `--fusion early|late|xattn`, `--split random|lofo`, `--seed 1`; `python dl_baselines.py yolo` trains YOLO26s-cls. The networks of the paper were trained on one NVIDIA RTX 5090 D with Python 3.12.3, PyTorch 2.8.0, timm 1.0.30 and Ultralytics 8.4.244.

The runs without the related images (Tables S7q and S7r) used an RTX 4090 D and the same options plus a list of images to leave out of training and validation. The control lists are `drop_random0.csv` for seed 42 and `drop_random1.csv` for seed 1:

```bash
python dl_baselines.py train --model efficientnet_b0 --input rgb --seed 42 --exclude outputs/extra/leakage/label_conflict_images.csv --cache outputs/dl_cache --drop outputs/revision8/residual/drop_related.csv --tag norelated
python dl_baselines.py train --model efficientnet_b0 --input rgb --seed 42 --exclude outputs/extra/leakage/label_conflict_images.csv --cache outputs/dl_cache --drop outputs/revision8/residual/drop_random0.csv --tag norandom
```

Their predictions are in `outputs/revision8/residual/networks_retrained_predictions.csv.gz`; the weights are not published. `python revision8_residual.py retrained` computes the tables from these predictions. To evaluate your own runs, move their folders into `outputs/revision8/residual/networks_retrained/` first.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce.py` | Runs the analysis and compares the results with the published tables |
| `app.py`, `depth_utils.py` | Feature extraction (29 colour/texture/shape + 13 depth features), classifiers, foreground masks |
| `data_preparation/` | `generate_depth.py` (depth maps), `assemble_from_kaggle.py` (folder layout) |
| `revision8_*.py` to `revision12_*.py` | Matching of photographs, groups and folds, checks of the split, the masks, the depth maps and the durian labels, verification of the networks, held-out seeds, tables and figures of the supplement |
| `extra_experiments.py`, `revision2_*.py` to `revision6_*.py` | Experiments and figures, see the table above |
| `dl_baselines.py` | Fine-tuned networks and zero-shot Grounding DINO + SAM 2.1 masks |
| `mask_annotation.py` | Browser annotation tool and scoring against our manual papaya and durian masks (`outputs/annotation/`) |
| `UI.py`, `test.py` | Tkinter GUI with 3D view, and a test script for saved models |
| `outputs/` | All result tables of the paper |

Some results belong to the first version of the paper and are kept as a record; they are not used in the current version: `outputs/ablation*/`, `outputs/revision2/masksens/`, `lofo_bootstrap.csv` and `lofo_cnn.csv` in `outputs/extra/loso/`, the folders `background`, `calibration`, `cam`, `comparison`, `sammask` and `tuned` in `outputs/extra/`, the score tables in `outputs/extra/dinov2/`, the tables on random splits and re-scoring in `outputs/extra/leakage/`, and the output of `aggregate_results.py`, `calibration_analysis.py` and `make_revision_figures.py` (except Fig. S1). Their cross-validated scores are based on the earlier hash groups, and no conclusion of the paper rests on them.

## Licence

The code is released under the MIT licence. The result files and the manual masks are released under CC BY 4.0 (see `LICENSE`).

## Citation

See `CITATION.cff`. Please also cite the original image collections listed above.
