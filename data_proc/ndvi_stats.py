import argparse
import glob
import json
import os
import logging
import sys
sys.path.append('/home/m.caros/work/3DSemanticSegmentation')

import laspy
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from utils.utils import get_ndvi

matplotlib.use('Agg')

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
)


def read_las_file(path):
    try:
        if path.lower().endswith('.laz'):
            try:
                from laspy import LazBackend
                for backend in (LazBackend.Lazrs, LazBackend.Laszip):
                    try:
                        return laspy.read(path, laz_backend=backend)
                    except Exception:
                        continue
            except Exception:
                pass
        return laspy.read(path)
    except Exception as exc:
        logging.warning(f"Failed to read {path}: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Compute NDVI stats and histogram for LAS/LAZ files.'
    )
    parser.add_argument('--in_dir', type=str, required=True, help='Input directory with LAS/LAZ files')
    parser.add_argument('--out_dir', type=str, default='data_proc/out_csv', help='Output directory')
    parser.add_argument('--bins', type=int, default=200, help='Histogram bins')
    parser.add_argument('--pattern', type=str, default='*.las', help='Glob pattern for LAS files')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    files += sorted(glob.glob(os.path.join(args.in_dir, '*.laz')))
    if not files:
        logging.info('No LAS/LAZ files found.')
        return

    hist_bins = np.linspace(-1.0, 1.0, args.bins + 1)
    hist_counts = np.zeros(args.bins, dtype=np.int64)

    count = 0
    sum_ndvi = 0.0
    sum_sq = 0.0

    for path in files:
        data = read_las_file(path)
        if data is None:
            continue

        if not (hasattr(data, 'nir') and hasattr(data, 'red')):
            logging.warning(f"Missing nir/red in {path}, skipping")
            continue

        nir = data.nir.astype(np.float32)
        red = data.red.astype(np.float32)
        if nir.size == 0:
            logging.warning(f"Empty point cloud in {path}, skipping")
            continue

        ndvi = get_ndvi(nir, red)
        ndvi = np.clip(ndvi, -1.0, 1.0)

        count += ndvi.size
        sum_ndvi += float(ndvi.sum())
        sum_sq += float((ndvi ** 2).sum())

        hist_counts += np.histogram(ndvi, bins=hist_bins)[0]

    if count == 0:
        logging.info('No NDVI values collected.')
        return

    mean_ndvi = sum_ndvi / count
    var_ndvi = (sum_sq / count) - (mean_ndvi ** 2)

    stats = {
        'count': int(count),
        'mean_ndvi': float(mean_ndvi),
        'var_ndvi': float(var_ndvi),
        'bins': args.bins,
    }

    stats_path = os.path.join(args.out_dir, 'ndvi_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    plt.figure(figsize=(8, 4))
    bin_centers = (hist_bins[:-1] + hist_bins[1:]) / 2
    plt.bar(bin_centers, hist_counts, width=hist_bins[1] - hist_bins[0])
    plt.title('NDVI Histogram')
    plt.xlabel('NDVI')
    plt.ylabel('Count')
    plt.tight_layout()

    hist_path = os.path.join(args.out_dir, 'ndvi_histogram.png')
    plt.savefig(hist_path, dpi=150)
    plt.close()

    logging.info(f"NDVI mean: {mean_ndvi:.6f}, var: {var_ndvi:.6f}")
    logging.info(f"Saved stats: {stats_path}")
    logging.info(f"Saved histogram: {hist_path}")


if __name__ == '__main__':
    main()
