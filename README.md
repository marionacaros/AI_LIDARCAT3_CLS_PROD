# AI_LIDARCAT3_CLS_PROD

LiDAR point-cloud classification and inference pipelines for the `LIDARCAT3` project. This repository focuses on batch-based preprocessing and inference for two main use cases:

- Power lines, transmission towers, and wind turbines
- Vehicles

The workflows are driven by shell scripts that read batch lists of LAS files, run preprocessing, and then execute model inference with checkpoint-based resumption.

This repository now also includes template shell scripts without hardcoded paths, so you can fill in your own environment values before running.

## Repository Overview

The project is organized around data preparation, inference, and experiment assets:

- `src/` contains the executable scripts for preprocessing, inference, testing, and pipeline orchestration.
- `doc_txt/llistes_inferencia/` stores the batch text files used to define each inference run.
- `dicts/` contains dataset partition files and supporting dictionaries.
- `notebooks/` includes exploratory notebooks and analysis utilities.
- `train_test_files/` stores train/test splits and related metadata.
- `utils/` contains shared helpers used across scripts.

## Main Pipelines

### 1. Towers, Power Lines, and Wind Turbines

Entry point:

- `src/run_pipeline_towers_inference.sh`

What it does:

- Reads batch definitions from `doc_txt/llistes_inferencia/`.
- Preprocesses each batch with `src/proc_towers_no_ground.py`.
- Runs inference with `src/infer_towers_votes_vectorized.py`.
- Stores intermediate preprocessing outputs and final predictions in separate batch folders.
- Writes batch timing information to `src/checkpoints_pipeline/pipeline_towers_times.csv`.

### 2. Vehicles

Entry point:

- `src/run_pipeline_vehicles_inference_espolla.sh`

What it does:

- Reads batch definitions from `doc_txt/llistes_inferencia/`.
- Preprocesses each batch with `src/proc_vehicles.py`.
- Runs inference with `src/infer_vehicles_vectorized.py`.
- Uses batch-level checkpoints to avoid repeating completed work.
- Writes batch timing information to `src/checkpoints_pipeline/pipeline_vehicles_times.csv`.

## Configurable Script Templates

If you want to run the pipelines in another environment, use the template scripts and fill in the variables yourself:

- `src/run_pipeline_towers_inference_template.sh`
- `src/run_pipeline_vehicles_inference_template.sh`
  These templates keep the pipeline logic but leave the environment-specific values empty, so you can define your own paths, Python interpreter, and checkpoints.

Each template includes a configuration block with:

- Repository-relative paths already filled in for the preprocessing and inference scripts, batch lists, and checkpoint folder
- Required paths to your Python executable, input data, outputs, and model checkpoint
- Optional batch selection through `START_BATCH_FILE`
- Runtime parameters such as point count, window size, stride, CPU workers, and inference device
- Short example placeholders next to each variable

## How the Pipelines Work

Both pipelines follow the same general flow:

1. Load the batch list files from `doc_txt/llistes_inferencia/`.
2. Preprocess the LAS tiles into model-ready point-cloud tensors.
3. Run inference with the selected checkpoint.
4. Save predictions and CSV summaries in model-specific output folders.
5. Create checkpoint files so the run can be resumed safely after interruptions.

## Checkpoints and Resuming

The scripts use `.done` files under `src/checkpoints_pipeline/` to mark completed steps. This prevents recomputing batches that were already finished successfully.

Typical checkpoint names include:

- `batch_X_towers_preprocess.done`
- `batch_X_towers_inference.done`
- `batch_X_vehicles_preprocess.done`
- `batch_X_vehicles_inference_1.done`
- `batch_X_vehicles_inference_2.done`

If a run is interrupted, re-running the same script will skip the steps that already have their checkpoint files.

## Expected Inputs

The pipelines assume batch lists are plain text files containing the LAS files to process. These lists are stored in:

- `doc_txt/llistes_inferencia/`

The scripts also expect access to the LiDAR source data and to the output folders defined inside each script.

## Requirements

The project is designed to run in a Linux environment with:

- Python
- PyTorch and the project-specific dependencies listed in `requirements.txt`
- Access to the LiDAR data directories referenced in the scripts
- A CUDA-capable GPU for the inference steps when `DEVICE="cuda"` is used

The template scripts are meant to be edited for your environment before running.

## Quick Start

1. Clone the repository.
2. Create or activate the Python environment you want to use.
3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Review the paths and checkpoints inside the pipeline script you want to run.
5. Launch the corresponding pipeline from the repository root.

## Running the Pipelines

From the repository root:

```bash
bash src/run_pipeline_towers_inference.sh
bash src/run_pipeline_vehicles_inference_espolla.sh
```

Before running, review the following variables inside each script:

- `PYTHON`
- `START_BATCH_FILE`
- `IN_PATH`
- `LISTS_DIR`
- `OUT_PATH`
- `PREDICTION_PATH`
- `MODEL_CHECKPOINT`

If you use the template scripts, fill in every required variable in the configuration block at the top of the file.

If you want to start from a specific batch list, set `START_BATCH_FILE` to the corresponding text file name. Leaving it empty or unset starts from the first batch.

## Output Structure

The scripts create batch-organized outputs similar to the following:

```text
OUT_PATH/
  batch_1/
    *.pt
  batch_2/
    *.pt

PREDICTION_PATH/
  MODEL_NAME/
    batch_1/
      *.las
      results_counts_*.csv
```

The model name is derived from the checkpoint filename so that different runs stay separated.

## Notes

- The repository is focused on batch inference workflows rather than a packaged command-line application.
- Several paths are hardcoded for the author’s working environment, so the scripts should be reviewed before reuse elsewhere.
- The batch timing CSV files under `src/checkpoints_pipeline/` can be used to track preprocessing and inference durations over time.

## Results

The figures below are example outputs from the inference pipelines. They show model predictions overlaid on aerial imagery and 3D viewer snapshots of the classified point clouds.

![Tower / power-line prediction overlay](image/README/1790170218997.png)

Prediction overlay for the power lines infrastructure in a mountainous area. The colored points show the detected model output on top of the orthophoto.


![Wind turbine prediction in map and 3D views](image/README/1790170269515.png)

Example of  wind-turbines predictions shown in a 2D map view and a 3D visualization.


![Vehicle-related prediction overlay in urban area](image/README/1790170184575.png)

Prediction of vehicles in an urban area, with points highlighted by the model over the aerial image.


![Vehicle-related prediction overlay in denser urban area](image/README/1790170197638.png)

Another urban prediction example showing model output over streets and buildings.


![Multi-class prediction with orthophoto and 3D profile](image/README/1790170348042.png)

Example of a multi-class prediction view combining a colored classification map, an orthophoto panel, and a 3D point-cloud profile.

## License

This repository is licensed under the ICGC Non-Commercial License. See [LICENSE](LICENSE) for the full text.