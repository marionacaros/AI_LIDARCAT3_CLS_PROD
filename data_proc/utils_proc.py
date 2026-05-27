import glob
import os

import matplotlib
import numpy as np
import rasterio
from rasterio.transform import rowcol

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def collect_input_files(in_path):
    files = glob.glob(os.path.join(in_path, '*.las'))
    files.extend(glob.glob(os.path.join(in_path, '*.laz')))
    return sorted(files)


def get_ndvi(nir, red):
    a = nir - red
    b = nir + red
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def extract_las_crs(data_f):
    """Extract CRS information from a LAS file header."""
    crs_info = {}
    header = data_f.header

    try:
        wkt = header.parse_wkt()
        if wkt:
            crs_info['wkt'] = wkt
    except (AttributeError, Exception):
        pass

    try:
        if hasattr(header, 'vlrs'):
            for vlr in header.vlrs:
                if hasattr(vlr, 'record_id') and vlr.record_id == 34735:
                    if hasattr(vlr, 'get_geokeys'):
                        geokeys = vlr.get_geokeys()
                        if geokeys and 'ProjectedCSTypeGeoKey' in geokeys:
                            crs_info['epsg'] = geokeys['ProjectedCSTypeGeoKey']
                        elif geokeys and 'GeographicTypeGeoKey' in geokeys:
                            crs_info['epsg'] = geokeys['GeographicTypeGeoKey']
    except (AttributeError, Exception):
        pass

    if not crs_info:
        crs_info['status'] = 'Unknown or not found in header'

    return crs_info


def print_las_info(data_f, file_path):
    """Print a compact but useful summary of a LAS/LAZ file."""
    header = data_f.header
    point_format = data_f.point_format
    file_name = os.path.basename(file_path)
    extension = os.path.splitext(file_path)[1].lower()
    class_values, class_counts = np.unique(data_f.classification, return_counts=True)

    print(f"\n=== LAS info: {file_name} ===")
    print(f"path: {file_path}")
    print(f"extension: {extension}")
    print(f"version: {header.version}")
    print(f"point format: {point_format}")
    print(f"points: {len(data_f.x)}")
    print(f"scales (x, y, z): {header.scales}")
    print(f"offsets (x, y, z): {header.offsets}")
    print(f"min bounds (x, y, z): {header.mins}")
    print(f"max bounds (x, y, z): {header.maxs}")

    crs_info = extract_las_crs(data_f)
    if 'epsg' in crs_info:
        print(f"EPSG code: {crs_info['epsg']}")
    if 'wkt' in crs_info:
        print(f"WKT: {crs_info['wkt']}")
    if 'status' in crs_info:
        print(f"CRS info: {crs_info['status']}")

    print(f"dimensions: {list(point_format.dimension_names)}")
    if hasattr(point_format, 'extra_dimension_names'):
        print(f"extra dimensions: {list(point_format.extra_dimension_names)}")
    print(f"has Distance attribute: {'Distance' in point_format.dimension_names}")
    print("classifications:")
    for cls, count in zip(class_values, class_counts):
        print(f"  class {int(cls)}: {int(count)}")


def save_small_block_plot(pc_w, f_name, block_name, vehicle_count, plot_dir=None):
    if plot_dir is None:
        plot_dir = os.path.join('data_proc', 'imgs_pc', 'small_blocks')
    os.makedirs(plot_dir, exist_ok=True)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    vehicle_mask = pc_w[:, 3] == 64.
    point_colors = np.where(vehicle_mask, 'tab:red', 'lightgray')

    ax.scatter(pc_w[:, 0], pc_w[:, 1], pc_w[:, 2], c=point_colors, s=3, alpha=0.85)
    ax.set_title(f'{f_name} {block_name} | points={pc_w.shape[0]} | vehicle={vehicle_count}')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=25, azim=45)
    fig.tight_layout()

    out_name = f'{f_name}_{block_name}_small.png' if block_name else f'{f_name}_small.png'
    fig.savefig(os.path.join(plot_dir, out_name), dpi=180, bbox_inches='tight')
    plt.close(fig)


def rasterize_top_view(pc_w, out_shape, transform):
    """Rasterize block points to a top-view grid using max Z per pixel."""
    height, width = out_shape
    nodata = -9999.0

    if pc_w.shape[0] == 0:
        return np.full((height, width), nodata, dtype=np.float32)

    rows, cols = rowcol(transform, pc_w[:, 0], pc_w[:, 1])
    rows = np.asarray(rows)
    cols = np.asarray(cols)

    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    if not np.any(valid):
        return np.full((height, width), nodata, dtype=np.float32)

    rows = rows[valid]
    cols = cols[valid]
    z_values = pc_w[valid, 2].astype(np.float32)

    flat_idx = rows * width + cols
    flat_grid = np.full(height * width, -np.inf, dtype=np.float32)
    np.maximum.at(flat_grid, flat_idx, z_values)

    grid = flat_grid.reshape((height, width))
    grid[grid == -np.inf] = nodata
    return grid


def save_debug_block_geotiffs(pc_w, mask_chunk, window, src, f_name, block_idx, out_dir):
    """Save aligned GeoTIFFs (mask and top-view point cloud) for debug checks."""
    os.makedirs(out_dir, exist_ok=True)

    window_transform = rasterio.windows.transform(window, src.transform)
    pc_top_view = rasterize_top_view(pc_w, mask_chunk.shape, window_transform)

    base_name = f'{f_name}_w{block_idx:04d}'
    mask_path = os.path.join(out_dir, f'{base_name}_mask.tif')
    pc_path = os.path.join(out_dir, f'{base_name}_pc_top.tif')

    mask_profile = {
        'driver': 'GTiff',
        'height': mask_chunk.shape[0],
        'width': mask_chunk.shape[1],
        'count': 1,
        'dtype': mask_chunk.dtype,
        'crs': src.crs,
        'transform': window_transform,
        'compress': 'lzw'
    }

    pc_profile = {
        'driver': 'GTiff',
        'height': mask_chunk.shape[0],
        'width': mask_chunk.shape[1],
        'count': 1,
        'dtype': 'float32',
        'crs': src.crs,
        'transform': window_transform,
        'nodata': -9999.0,
        'compress': 'lzw'
    }

    with rasterio.open(mask_path, 'w', **mask_profile) as dst_mask:
        dst_mask.write(mask_chunk, 1)

    with rasterio.open(pc_path, 'w', **pc_profile) as dst_pc:
        dst_pc.write(pc_top_view, 1)