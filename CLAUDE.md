# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Production pipelines for point-wise classification of ICGC LIDARCAT3 airborne LiDAR with PointNet++. Two independent models share the same code base:

- **Towers**: transmission towers, power lines and wind turbines (80x80 m windows).
- **Vehicles**: vehicles in urban areas (25x25 m windows, restricted by an urban mask raster).

There is no build step, linter config or unit-test suite. `src/test_*_segmentation.py` are evaluation scripts (load a checkpoint, compute IoU and a confusion matrix), not tests. Comments, log messages and shell output are a mix of Catalan, Spanish and English; keep the language of the surrounding code.

## Commands

Run everything from the repo root. Python scripts add the project root to `sys.path` themselves, but shell scripts, checkpoint directories (`src/checkpoints/...`), `doc_txt/...` and `train_test_files/...` are referenced by relative path. The interpreter used on the training machine is `/home/m.caros/anaconda3/envs/prod_pytorch10/bin/python` (hard-coded as `PYTHON` in the pipeline scripts).

```bash
# Full batch inference (preprocess + infer per batch list, resumable)
bash src/run_pipeline_towers_inference.sh
bash src/run_pipeline_vehicles_inference_espolla.sh

# Individual stages - towers
python src/proc_towers_no_ground.py --in_path <LAZ dir> --file_list <txt> --out_path <dir> --store_double
python src/train_towers_segmentation.py --paths_list_files train_test_files/<split dir> [--model_checkpoint <pth>]
python src/test_towers_segmentation.py --model_checkpoint <pth>
python src/infer_towers_votes_vectorized.py --in_path <dir of .pt> --output_dir <dir> --model_checkpoint <pth>

# Individual stages - vehicles
python src/proc_vehicles.py --in_path <LAZ dir> --file_list <txt> --out_path <dir> --store_double
python src/train_vehicles_segmentation.py --paths_list_files train_test_files/<split dir> [--checkpoint <pth>]
python src/test_vehicles_segmentation.py --model_checkpoint <pth> --batch_size 64
python src/infer_vehicles_vectorized.py --in_path <dir of .pt> --output_dir <dir> --model_checkpoint <pth>

# Precision / recall / F1 from a stored confusion matrix
python src/compute_metrics_from_cm.py
```

Argparse defaults are edited in place and point at the author's mounts (`/mnt/QPcotLIDev01/...`, `/mnt/lidar_BK/...`, `/dades/LIDAR/...`); read the `__main__` block before running. `src/templates/run_pipeline_*_inference_template.sh` are portable versions of the pipeline scripts: fill in the empty variables and run them from any directory (they `cd` to the repo root). Unlike the main scripts, they validate paths up front, default `CHECKPOINT_DIR` to `OUT_PATH/checkpoints_pipeline`, and include the model name in the inference `.done` marker.

Note the resume flag differs between training scripts: towers uses `--model_checkpoint` (it also declares an unused `--checkpoint`), vehicles uses `--checkpoint`.

Training logs loss, accuracy (vehicles), per-class IoU, learning rate and the hyperparameters (as text) to TensorBoard, with one writer for train and one for val under `src/runs/{towers,vehicles}/<NAME>_{train,val}`; view with `tensorboard --logdir src/runs/towers`. Validation figures from `plot_pc_tensorboard` go both to TensorBoard and to `src/runs/figures/<NAME>/`. Checkpoints are written to `src/checkpoints/all_towers` / `all_vehicles` (gitignored) both on best validation loss and on best validation IoU of the target class (`<name>_bestIouVal`); models chosen for production are kept under `src/checkpoints/best_towers` / `best_vehicles`. A checkpoint is a dict with `model`, `optimizer`, `weights`, `batch_size`, `lr`, `number_of_points`, `epoch`.

## Batch pipeline scripts

`src/run_pipeline_*_inference.sh` iterate over the sorted `doc_txt/llistes_inferencia/blocs_per_inferir_NN.txt` lists (one batch of LAZ tile names per file). For each batch they preprocess into a per-batch folder of `.pt` windows, then run inference into `PREDICTION_PATH/<model name>/batch_<id>/`. Completed stages are marked with `.done` files in `src/checkpoints_pipeline/` and skipped on rerun; timings are appended to `pipeline_{towers,vehicles}_times.csv` there. They check free disk space on `OUT_PATH` before each batch and abort below a threshold.

To resume, set `START_BATCH_FILE` (batch) and the per-batch `TILE_INDEX` override that is passed as `--start_tile_index` (tile within a batch). These scripts are edited between runs, so expect leftover state such as a hard-coded `TILE_INDEX` for one batch, a commented-out inference block or a `break` after the first batch; check before launching.

## Data contract

Both preprocessors read LAS/LAZ tiles that must carry a `Distance` extra dimension (height above ground, mm), drop classes 7, 9, 12, 18, 135, split the tile into overlapping windows and save one tensor per window with 8 columns:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| x | y | z | LAS class | intensity / 5000 | NDVI | HAG / max_height | point id |

- `max_height` is 200 m for towers and 50 m for vehicles, so the HAG column is not comparable between the two datasets.
- Point id is the index within the filtered tile; inference uses it to merge predictions from overlapping windows. Use `--store_double` for inference data so real coordinates survive (the datasets cast to float32 only after copying raw xyz).
- Filenames are `<prefix>_<DATASET>_<tile>_w<i>.pt`. The prefix encodes content (`tower_`, `lines_`, `windturbine_`, `vehicle_`, else `pc_`) and the tile id is recovered downstream with `split('_')[-2]`, so dataset and tile names must not break that position.
- Towers: windows need ≥ `n_points` (8000) points and max HAG > 5 m; ground is dropped when enough non-ground points remain (`utils.utils.preprocessing`).
- Vehicles: ground is thinned to 70 % and points above 7 m to 30 % before windowing; a window is kept only if it overlaps the urban mask GeoTIFF (`--urban_mask_path`, default on the author's mount; bypass with `--no_urban_mask`), has ≥ 1200 points and some ground or bridge points; sparse windows are padded with duplicated ground points up to 4096.

`src/datasets.py` turns these into model inputs. `N_CLASSES = 5` in `src/config.py` is shared by both models, but the class meanings and the input channels differ:

| | Towers (`CAT3Dataset`, `CAT3SamplingDataset`) | Vehicles (`vehiclesDataset`, `vehiclesSamplingDataset`) |
|---|---|---|
| Input channels | x, y, HAG, I, NDVI, z (6) | x, y, log-HAG, I, NDVI, is_ground, is_bridge, z (8) |
| `num_feat` | `N_FEATURES_TOWERS = 3` | `N_FEATURES = 5` |
| 0 | ground (LAS 2, 8, 75) | Terreny (2, 8, 75, bridges 17) |
| 1 | tower (15) | Vehicles (64) |
| 2 | lines (14) | Edificis (6, 77) |
| 3 | wind turbine (68) | Façanes (76) |
| 4 | surrounding (default) | Altres (default) |

`PointNet2(num_feat=k)` expects `k + 3` input channels and uses the first three as its coordinates for sampling and grouping. Those are x, y and **HAG** (log-scaled with `HAG_LOG_ALPHA` for vehicles), not raw z; z is passed as a trailing feature. Reordering channels in a dataset therefore changes the model geometry and invalidates existing checkpoints.

The `*SamplingDataset` variants are for test/inference: they also return point ids and raw xyz. The towers one returns every point of a window as a stack of fixed-size samplings (`get_sampled_sequence`), so its DataLoader batch size must stay 1; the vehicles one returns a single 4096-point sample per window and is batched normally.

## Inference logic

- **Towers** (`infer_towers_votes_vectorized.py`): processes one tile at a time. For each window it runs up to `VOTES` passes: the dataset's samplings, a re-randomised sampling, then, only if points received conflicting votes, KNN sampling concentrated around the uncertain points (`knn_exp_prob`, `N_SAMPLES` samplings). One-hot predictions are accumulated with `scatter_add_` into a per-tile table indexed by point id (`MAX_ID` rows) and the argmax is taken. `refine` then grows line/tower/turbine labels to neighbours within a radius, classes below their `MIN_PTS_*` threshold are collapsed to surrounding, and only object points are written. A window with no class above threshold leaves the voting loop early.
- **Vehicles** (`infer_vehicles_vectorized.py`): a single forward pass per window, followed by rule-based post-processing from `utils/utils.py` (`apply_ground_postprocess` using the `is_ground` channel, `rm_small_vehicle_preds`, `rm_vehicles_above_threshold` on HAG), then a majority vote per point id across overlapping windows. Only class 1 points are written, as LAS class 64.

Both write one LAS (v1.4) per tile containing only detected object points, plus a `results_counts*.csv` that is versioned (`_v2`, ...) instead of overwritten. All voting and post-processing thresholds live in `src/config.py`.

## Things to know before changing code

- Dataset `__getitem__` methods wrap everything in `try/except` and fall through to the next index on any error, printing `ERROR LLEGINT TILE ...`. This is meant for unreachable network mounts, but it also hides programming errors in the dataset code: a bug that affects every sample shows up as a wall of those messages and then a `RecursionError`, not a traceback.
- Towers train on 4096 points sampled per window in the dataset, while tower inference samples 8000 (`--n_sampled_p`, `N_POINTS` in the pipeline script); vehicles use 4096 for both.
- Rotation and colour dropout are applied in different places: inside `PointCloudTransform` in the dataset for towers (which also transposes to `[C, N]`), and inside `train_loop` for vehicles.
- Model names are derived from checkpoint filenames with `.split(':')[0].split('.')[0]`, so a dot inside the name (e.g. `iou76.7`) truncates it.
- `.gitignore` excludes `src/runs/`, the `all_*` checkpoint dirs and result plots.
