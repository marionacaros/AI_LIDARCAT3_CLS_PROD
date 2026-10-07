# CUDA out-of-memory on very dense sub-tiles (tower inference)

Date: 2026-10-07
Script: `src/infer_towers_votes_vectorized.py`

## Summary

Tower / line / wind-turbine inference crashed with a CUDA out-of-memory error on one very dense
sub-tile. The point-count filter that was meant to reject such sub-tiles was never executed.
The filter now runs inside the inference loop, and the limit is 512,000 points, which
corresponds to a maximum batch of 64 samplings of 8000 points in one forward pass.

## The error

Lot 11 stopped after tile `L3v1ETOHca444629` (2159/2479), on the next tile:

```
File "src/infer_towers_votes_vectorized.py", line 181, in test
    preds, _ = model(pc)  # [batch, dims, n_points]
...
File "src/models/pointnet2_utils.py", line 123, in query_ball_point
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 9.40 GiB.
```

## Cause

### 1. The filter was not running

`MAX_DENSE_PC_POINTS` (`src/config.py`) was passed to the dataset as
`CAT3SamplingDataset(max_n_points=...)`. The dataset only reads that value in `check_file()`,
and `check_file()` is only called from `__init__` when `filtered_paths_file` is not `None`.
The inference script passes `filtered_paths_file=None`, so no sub-tile was ever rejected,
whatever the value of the threshold.

### 2. GPU memory grows with the number of points in the sub-tile

Each sub-tile is split into samplings of `n_sampled_p` points (8000) by
`get_sampled_sequence`, and all of them go through the model in a single forward pass:

```
batch size = ceil(points in sub-tile / 8000)
```

The first set-abstraction layer (`query_ball_point`) builds an int64 tensor of shape
`[batch, 1024, 8000]`, i.e. 65.5 MB per sampling, and then sorts it, which creates two more
tensors of the same size.

The failed allocation of 9.40 GiB is exactly a batch of 154 samplings:

```
154 x 1024 x 8000 x 8 bytes = 9.40 GiB
154 x 8000 points           = ~1.23 M points in one sub-tile
```

So the sub-tile had about 1.23 M points, roughly 2.5 times the limit that was configured.

## What changed

### `src/config.py`

```python
MAX_DENSE_PC_POINTS = 512_000 # 64 samplings x 8000 pts = max batch size in one forward pass
```

Previously 500,000. The new value is the point count that gives a batch of exactly 64.

### `src/infer_towers_votes_vectorized.py`

At the top of the dataloader loop in `test()`, right after unpacking the batch:

```python
# skip very dense clouds (all forest, no target objects) to bound the batch size of the forward pass
if n_o_points.item() > MAX_DENSE_PC_POINTS:
    logging.warning(f'SKIPPED {file_name[0]} with {n_o_points.item()} points (> {MAX_DENSE_PC_POINTS})')
    continue
```

The forward pass itself is unchanged: `preds, _ = model(pc)` with the whole sub-tile in one
batch.

No other file was modified. `src/datasets.py` and the model code are untouched.

## Resulting behaviour

- Sub-tiles with more than 512,000 points are skipped and logged with a `SKIPPED` warning.
  They contribute no detections to the output tile.
- The batch of the forward pass is at most 64 samplings in every vote:
  - vote 0 and vote 1: `ceil(points / 8000)`, at most 64;
  - duplicated samplings (only for sub-tiles under 256,000 points): at most 62;
  - KNN uncertainty sampling: `N_SAMPLES` = 32.

## Assumptions and limits

- **Skipped sub-tiles are assumed to contain no target objects.** A sub-tile of 80 x 80 m with
  more than 512,000 points is taken to be dense forest. If a tower or line sits inside such a
  sub-tile, it will not be detected. The `SKIPPED` warnings in the log list every sub-tile this
  applies to.
- **The limit is tied to 8000 points per sampling.** `MAX_DENSE_PC_POINTS` is a fixed point
  count. If `--n_sampled_p` is changed, the maximum batch is no longer 64
  (`max batch = MAX_DENSE_PC_POINTS / n_sampled_p`) and the constant should be adjusted.
- **Estimated peak GPU memory at the limit is about 16 GB** (about 0.25 GB per sampling in
  `query_ball_point`). This figure is calculated from the tensor sizes, not measured.
- The count used for the check is the number of points in the `.pt` file before any class
  filtering (`remove_classes` is currently not used in this script).
- The skip happens after the dataset has loaded and sampled the file, so a skipped sub-tile
  still costs its load time, but nothing is sent to the GPU.

## Status

The changes have not been run yet.

To check them, re-run lot 11 from the tile that failed (index 2160 in the sorted tile list):

```
python src/infer_towers_votes_vectorized.py --in_path <lot 11 dataset> --output_dir <output dir> --start_tile_index 2160
```

Expected: a `SKIPPED ... points` warning for the dense sub-tile, and the run continues to the
end of the lot.

## Alternatives that were considered and not applied

- **Running the forward pass in chunks** (for example 32 or 64 samplings per model call). This
  would allow sub-tiles of any size to be classified with bounded memory. Not applied: dense
  sub-tiles are skipped instead.
- **Replacing the full sort in `query_ball_point` with a top-k**
  (`group_idx.topk(nsample, dim=-1, largest=False, sorted=True)[0]`). Same result with about a
  third of the peak memory. Not applied because it changes model code shared with training.
- **Using the dataset's `filtered_paths_file` / `check_file()` path.** It applies the same
  limit, but it loads every `.pt` file a second time before inference starts.
