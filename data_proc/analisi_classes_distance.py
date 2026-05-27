"""Analyze LAS/LAZ files for point cloud statistics.

Generates:
- Class distribution histograms and CSV
- Distance distribution histograms and CSV
- Distance quantile statistics and CSV
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path(
	"/mnt/QPcotLIDev01/LiDAR/Test_TER_Vehicles/Blocs_Edicio_Vehicles"
)
DEFAULT_OUTPUT = Path("/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/data_proc")


def load_laspy():
	"""Dynamically load laspy library."""
	try:
		return importlib.import_module("laspy")
	except ImportError as exc:
		raise ImportError("Install laspy: pip install laspy") from exc


def load_matplotlib():
	"""Dynamically load matplotlib library."""
	try:
		matplotlib = importlib.import_module("matplotlib")
		matplotlib.use("Agg")
		return importlib.import_module("matplotlib.pyplot")
	except ImportError as exc:
		raise ImportError("Install matplotlib: pip install matplotlib") from exc


def print_progress(current: int, total: int, width: int = 30) -> None:
	"""Print a single-line progress bar."""
	if total <= 0:
		return
	ratio = current / total
	filled = int(width * ratio)
	bar = "#" * filled + "-" * (width - filled)
	percent = ratio * 100
	sys.stdout.write(f"\rProcessing: [{bar}] {current}/{total} ({percent:5.1f}%)")
	sys.stdout.flush()
	if current == total:
		sys.stdout.write("\n")
		sys.stdout.flush()


def collect_las_files(root_dir: Path, recursive: bool = True) -> list[Path]:
	"""Find all LAS/LAZ files in directory."""
	pattern = "*.las" if not recursive else "**/*.las"
	files = list(root_dir.glob(pattern))
	
	pattern = "*.laz" if not recursive else "**/*.laz"
	files += list(root_dir.glob(pattern))
	
	return sorted(files)


def process_las_files(root_dir: Path, recursive: bool = True) -> tuple[np.ndarray, np.ndarray]:
	"""Process all LAS/LAZ files and extract distances and classifications."""
	laspy = load_laspy()
	files = collect_las_files(root_dir, recursive)
	
	if not files:
		print("No LAS/LAZ files found.")
		return np.array([]), np.zeros(256, dtype=np.int64)
	
	all_distances = []
	class_counts = np.zeros(256, dtype=np.int64)
	
	for idx, file_path in enumerate(files, start=1):
		try:
			with laspy.open(file_path) as reader:
				for points in reader.chunk_iterator(1_000_000):
					# Collect distances
					all_distances.append(
						np.asarray(points.Distance, dtype=np.float32) / 1000.0
					)
					# Count classifications
					classifications = np.asarray(points.classification, dtype=np.uint8)
					class_counts += np.bincount(classifications, minlength=256)
		except Exception as exc:
			print(f"[WARNING] {file_path}: {exc}")
		finally:
			print_progress(idx, len(files))
	
	distances = np.concatenate(all_distances) if all_distances else np.array([])
	return distances, class_counts


def save_histogram(x_labels: list, y_values: list, title: str, xlabel: str, 
				   ylabel: str, output_path: Path, colors: list | None = None) -> Path | None:
	"""Generic histogram saver."""
	if not y_values or all(v == 0 for v in y_values):
		print(f"No data available for {title}")
		return None
	
	plt = load_matplotlib()
	if colors is None:
		colors = ["#2a9d8f"] * len(x_labels)
	
	fig, ax = plt.subplots(figsize=(12, 6))
	bars = ax.bar(range(len(x_labels)), y_values, color=colors, edgecolor="black", linewidth=1.5)
	
	# Add value labels on bars
	for bar, val in zip(bars, y_values):
		height = bar.get_height()
		if height > 0:
			ax.text(bar.get_x() + bar.get_width()/2., height,
					f"{int(val):,}", ha="center", va="bottom", fontweight="bold")
	
	ax.set_xticks(range(len(x_labels)))
	ax.set_xticklabels(x_labels)
	ax.set_xlabel(xlabel, fontsize=12)
	ax.set_ylabel(ylabel, fontsize=12)
	ax.set_title(title, fontsize=14, fontweight="bold")
	ax.grid(axis="y", linestyle="--", alpha=0.4)
	
	fig.tight_layout()
	fig.savefig(output_path, dpi=180)
	plt.close(fig)
	return output_path


def save_csv(rows: list[list], headers: list[str], output_path: Path) -> Path:
	"""Generic CSV saver."""
	with open(output_path, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(headers)
		writer.writerows(rows)
	return output_path


def save_class_histogram(class_counts: np.ndarray, output_path: Path) -> Path | None:
	"""Save class distribution histogram (log scale)."""
	non_zero = np.where(class_counts > 0)[0]
	if len(non_zero) == 0:
		return None
	
	plt = load_matplotlib()
	fig, ax = plt.subplots(figsize=(14, 6))
	ax.bar(non_zero, class_counts[non_zero], color="#2a9d8f")
	ax.set_yscale("log")
	ax.set_xlabel("Class ID")
	ax.set_ylabel("Count (log scale)")
	ax.set_title("Point Counts per Class")
	ax.grid(axis="y", linestyle="--", alpha=0.4)
	fig.tight_layout()
	fig.savefig(output_path, dpi=180)
	plt.close(fig)
	return output_path


def save_class_counts_csv(class_counts: np.ndarray, output_path: Path) -> Path:
	"""Save class counts to CSV."""
	rows = []
	for cls_id, cnt in enumerate(class_counts):
		if cnt > 0:
			rows.append([int(cls_id), int(cnt)])
	return save_csv(rows, ["class_id", "count"], output_path)


def save_distance_histogram(distances: np.ndarray, output_path: Path) -> Path | None:
	"""Save distance distribution histogram (fixed ranges)."""
	if len(distances) == 0:
		return None
	
	bins = [0, 3, 10, np.inf]
	labels = ["0-3m", "3-10m", ">10m"]
	counts, _ = np.histogram(distances, bins=bins)
	colors = ["#e76f51", "#f4a261", "#2a9d8f"]
	
	result = save_histogram(labels, counts.tolist(), "Distance Distribution",
						   "Distance Range", "Count", output_path, colors)
	
	# Print summary
	if result:
		total = np.sum(counts)
		print("Distance distribution:")
		for label, count in zip(labels, counts):
			pct = (count / total) * 100 if total > 0 else 0
			print(f"  {label}: {int(count):,} ({pct:.1f}%)")
	
	return result


def save_distance_counts_csv(distances: np.ndarray, output_path: Path) -> Path:
	"""Save distance range counts to CSV."""
	if len(distances) == 0:
		return output_path
	
	bins = [0, 3, 10, np.inf]
	labels = ["0-3m", "3-10m", ">10m"]
	counts, _ = np.histogram(distances, bins=bins)
	total = np.sum(counts)
	
	rows = []
	for label, count in zip(labels, counts):
		pct = (count / total) * 100 if total > 0 else 0
		rows.append([label, int(count), f"{pct:.2f}"])
	
	return save_csv(rows, ["distance_range", "count", "percentage"], output_path)


def save_distance_quantile_histogram(distances: np.ndarray, output_path: Path) -> Path | None:
	"""Save distance quantile distribution histogram."""
	if len(distances) == 0:
		return None
	
	min_d = np.min(distances)
	q1 = np.percentile(distances, 25)
	med = np.percentile(distances, 50)
	q3 = np.percentile(distances, 75)
	max_d = np.max(distances)
	
	bins = [min_d - 0.1, q1, med, q3, max_d + 0.1]
	labels = [f"Min-Q1\n({min_d:.2f}-{q1:.2f}m)",
			 f"Q1-Med\n({q1:.2f}-{med:.2f}m)",
			 f"Med-Q3\n({med:.2f}-{q3:.2f}m)",
			 f"Q3-Max\n({q3:.2f}-{max_d:.2f}m)"]
	counts, _ = np.histogram(distances, bins=bins)
	colors = ["#e76f51", "#f4a261", "#2a9d8f", "#264653"]
	
	title = f"Distance by Quantiles (Min={min_d:.2f}m, Max={max_d:.2f}m)"
	result = save_histogram(labels, counts.tolist(), title,
						   "Quantile Range", "Count", output_path, colors)
	
	# Print summary
	if result:
		print(f"\nDistance quantiles:")
		print(f"  Min: {min_d:.2f}m")
		print(f"  Q1:  {q1:.2f}m")
		print(f"  Med: {med:.2f}m")
		print(f"  Q3:  {q3:.2f}m")
		print(f"  Max: {max_d:.2f}m")
	
	return result


def save_distance_quantile_csv(distances: np.ndarray, output_path: Path) -> Path:
	"""Save distance quantile statistics to CSV."""
	if len(distances) == 0:
		return output_path
	
	stats = [
		["Minimum", f"{np.min(distances):.4f}"],
		["Q1 (25%)", f"{np.percentile(distances, 25):.4f}"],
		["Median (50%)", f"{np.percentile(distances, 50):.4f}"],
		["Q3 (75%)", f"{np.percentile(distances, 75):.4f}"],
		["Maximum", f"{np.max(distances):.4f}"],
		["Mean", f"{np.mean(distances):.4f}"],
		["Std Dev", f"{np.std(distances):.4f}"],
		["Total Points", str(len(distances))],
	]
	
	return save_csv(stats, ["Statistic", "Value (m)"], output_path)




def parse_args() -> argparse.Namespace:
	"""Parse command line arguments."""
	parser = argparse.ArgumentParser(
		description="Analyze LAS/LAZ point cloud files for distance and class distributions."
	)
	parser.add_argument(
		"--root",
		type=Path,
		default=DEFAULT_ROOT,
		help=f"Input folder (default: {DEFAULT_ROOT})",
	)
	parser.add_argument(
		"--class-id",
		type=int,
		default=68,
		help="Target class ID (default: 68)",
	)
	parser.add_argument(
		"--out-dir",
		type=Path,
		default=DEFAULT_OUTPUT,
		help=f"Output folder (default: {DEFAULT_OUTPUT})",
	)
	parser.add_argument(
		"--non-recursive",
		action="store_true",
		help="Only scan root directory, not subdirectories",
	)
	return parser.parse_args()


def main() -> None:
	"""Main execution."""
	args = parse_args()
	
	# Validate input
	if not args.root.exists() or not args.root.is_dir():
		raise FileNotFoundError(f"Not found: {args.root}")
	
	# Create output directory
	args.out_dir.mkdir(parents=True, exist_ok=True)
	
	# Process files
	print(f"\nScanning: {args.root}")
	distances, class_counts = process_las_files(args.root, not args.non_recursive)
	
	# Save class analysis
	print("\nSaving class analysis...")
	class_hist = save_class_histogram(class_counts, args.out_dir / "class_histogram_log.png")
	class_csv = save_class_counts_csv(class_counts, args.out_dir / "class_counts.csv")
	
	# Save distance analysis
	print("\nSaving distance analysis...")
	dist_hist = save_distance_histogram(distances, args.out_dir / "distance_histogram.png")
	dist_csv = save_distance_counts_csv(distances, args.out_dir / "distance_counts.csv")
	
	# Save distance quantiles
	print("\nSaving distance quantiles...")
	quantile_hist = save_distance_quantile_histogram(distances, args.out_dir / "distance_quantile_histogram.png")
	quantile_csv = save_distance_quantile_csv(distances, args.out_dir / "distance_quantile_stats.csv")
	
	# Summary
	print(f"\n{'='*60}")
	print(f"Output directory: {args.out_dir}")
	print(f"{'='*60}")
	if class_hist:
		print(f"✓ {class_hist.name}")
	if class_csv:
		print(f"✓ {class_csv.name}")
	if dist_hist:
		print(f"✓ {dist_hist.name}")
	if dist_csv:
		print(f"✓ {dist_csv.name}")
	if quantile_hist:
		print(f"✓ {quantile_hist.name}")
	if quantile_csv:
		print(f"✓ {quantile_csv.name}")
	print(f"{'='*60}")


if __name__ == "__main__":
	main()
