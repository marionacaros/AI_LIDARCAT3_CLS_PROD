# AI_LIDARCAT3_CLS_PROD

Production pipelines for point-wise classification of ICGC `LIDARCAT3` airborne LiDAR with PointNet++. Two independent models share the same code base:

| Model | Detects | Window | Notes |
|---|---|---|---|
| Towers | Transmission towers, power lines, wind turbines | 80 x 80 m | Multi-pass voting per window, then neighbourhood refinement |
| Vehicles | Vehicles in urban areas | 25 x 25 m | Restricted to windows that overlap an urban mask raster |

The production workflow is batch inference driven by shell scripts: they read lists of LAS/LAZ tiles, preprocess them into model-ready windows, run the selected checkpoint and write one LAS per tile with the detected object points. Completed steps are marked so interrupted runs can be resumed.

## Repository Overview

- `src/` – preprocessing, training, evaluation and inference scripts, `config.py` (classes and inference thresholds), `datasets.py` and the model definition (`models/`).
- `src/templates/` – batch inference pipeline scripts to configure for your environment.
- `src/checkpoints/best_towers/`, `src/checkpoints/best_vehicles/` – trained models used in production.
- `utils/` – shared helpers (preprocessing, post-processing, metrics, plotting).
- `data_proc/` – scripts to build train/test and inference lists and to analyse or plot point clouds.
- `doc_txt/llistes_inferencia/` – batch lists (`blocs_per_inferir_NN.txt`) that define each inference run.
- `train_test_files/` – train/test splits used for training and evaluation.
- `dicts/` – dataset tile partition files.
- `notebooks/` – exploratory and analysis notebooks.

## Requirements

- Linux
- Python 3.10 with the dependencies in `requirements.txt` (PyTorch 2.3, laspy + lazrs, rasterio, ...)
- A CUDA-capable GPU for training and for inference with `DEVICE="cuda"`
- Access to the LiDAR source tiles. They must contain the `Distance` extra dimension (height above ground, in mm).

```bash
pip install -r requirements.txt
```

## Batch Inference Pipelines

```bash
bash src/templates/run_pipeline_towers_inference_template.sh
bash src/templates/run_pipeline_vehicles_inference_template.sh
```

| | Towers | Vehicles |
|---|---|---|
| Preprocessing | `src/proc_towers_no_ground.py` | `src/proc_vehicles.py` |
| Inference | `src/infer_towers_votes_vectorized.py` | `src/infer_vehicles_vectorized.py` |
| Default points / window / stride | 8000 / 80 m / 65.714 m | 4096 / 25 m / 20 m |

Both pipelines follow the same flow for each batch list in `doc_txt/llistes_inferencia/` (processed in sorted order):

1. Check that there is enough free disk space on `OUT_PATH`, and abort below the critical threshold.
2. Preprocess the tiles into overlapping windows saved as `.pt` tensors in `OUT_PATH/batch_<id>/`.
3. Run inference into `PREDICTION_PATH/<model name>/batch_<id>/`.
4. Write a `.done` marker per completed step and append the timings to `pipeline_{towers,vehicles}_times.csv` in `CHECKPOINT_DIR`.

### Configuration

Before running, fill in the empty variables in the configuration block at the top of the script. Each variable has a short comment and an example:

- `PYTHON` – Python executable with the project dependencies
- `IN_PATH` – directory with the source LAS/LAZ tiles
- `OUT_PATH`, `PREDICTION_PATH` – preprocessing and prediction outputs
- `MODEL_CHECKPOINT` – trained model, e.g. one from `src/checkpoints/best_towers/` or `best_vehicles/`
- `CHECKPOINT_DIR` – where `.done` markers and timings are stored (defaults to `OUT_PATH/checkpoints_pipeline`)

The scripts can be launched from any directory (they `cd` to the repository root) and check the required paths before starting. Runtime parameters (points per window, window size, stride, CPU workers, device, disk space thresholds, urban mask for vehicles) come with production defaults.

## Checkpoints and Resuming

Completed steps are marked with `.done` files in `CHECKPOINT_DIR`:

- `batch_X_towers_preprocess.done`, `batch_X_towers_inference_<model name>.done`
- `batch_X_vehicles_preprocess.done`, `batch_X_vehicles_inference_<model name>.done`

Re-running a script skips every step that already has a marker. Because the inference marker includes the model name, running a different model on the same batch is not skipped. To repeat a step, delete its `.done` file. To resume an interrupted run, set `START_BATCH_FILE` (batch list to start from) and `START_TILE_INDEX` (tile within that batch).

## Output Structure

```text
OUT_PATH/
  batch_1/
    <prefix>_<DATASET>_<tile>_w<i>.pt
  batch_2/
    ...

PREDICTION_PATH/
  <model name>/
    batch_1/
      <tile>.las
      results_counts*.csv
```

- Each output LAS (v1.4) contains only the detected object points of one tile. Vehicles are written as LAS class 64.
- `results_counts*.csv` files are versioned (`_v2`, ...) rather than overwritten.
- The model name comes from the checkpoint filename (`name.split('.')[0]`), so avoid dots in checkpoint names (e.g. `iou76.7`).

## Running Individual Stages

All scripts are run from the repository root. Argparse defaults point to the author's mounts, so check the `__main__` block of each script before running it.

```bash
# Towers
python src/proc_towers_no_ground.py --in_path <LAZ dir> --file_list <txt> --out_path <dir> --store_double
python src/train_towers_segmentation.py --paths_list_files train_test_files/<split dir> [--model_checkpoint <pth>]
python src/test_towers_segmentation.py --model_checkpoint <pth>
python src/infer_towers_votes_vectorized.py --in_path <dir of .pt> --output_dir <dir> --model_checkpoint <pth>

# Vehicles
python src/proc_vehicles.py --in_path <LAZ dir> --file_list <txt> --out_path <dir> --store_double
python src/train_vehicles_segmentation.py --paths_list_files train_test_files/<split dir> [--checkpoint <pth>]
python src/test_vehicles_segmentation.py --model_checkpoint <pth> --batch_size 64
python src/infer_vehicles_vectorized.py --in_path <dir of .pt> --output_dir <dir> --model_checkpoint <pth>

# Precision / recall / F1 from a stored confusion matrix
python src/compute_metrics_from_cm.py
```

- Use `--store_double` when preprocessing for inference so the real coordinates are kept in the output LAS.
- Training logs loss, per-class IoU and learning rate to TensorBoard, and saves a checkpoint on the best validation loss and on the best validation IoU of the target class.
- The voting and post-processing thresholds used at inference are in `src/config.py`.

## Results

The figures below are example outputs from the inference pipelines. They show model predictions overlaid on aerial imagery and 3D viewer snapshots of the classified point clouds.

![Tower / power-line prediction overlay](image/README/1790170218997.png)

Prediction overlay for the power lines infrastructure in a mountainous area. The colored points show the detected model output on top of the orthophoto.


![Wind turbine prediction in map and 3D views](image/README/1790170269515.png)

Example of wind-turbine predictions shown in a 2D map view and a 3D visualization.


![Vehicle-related prediction overlay in urban area](image/README/1790170184575.png)

Prediction of vehicles in an urban area, with points highlighted by the model over the aerial image.


![Vehicle-related prediction overlay in denser urban area](image/README/1790170197638.png)

Another urban prediction example showing model output over streets and buildings.


![Multi-class prediction with orthophoto and 3D profile](image/README/1790170348042.png)

Example of a multi-class prediction view combining a colored classification map, an orthophoto panel, and a 3D point-cloud profile.

## License

This repository is licensed under the ICGC Non-Commercial License. See [LICENSE](LICENSE) for the full text.
