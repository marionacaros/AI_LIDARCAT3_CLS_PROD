import argparse
from tqdm import tqdm
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from utils.utils import *
import time
import multiprocessing
import logging
import csv
import numpy as np
import matplotlib
import utils_proc as proc_utils
 
matplotlib.use('Agg')

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                    level=logging.INFO,
                    datefmt='%Y-%m-%d %H:%M:%S')

from utils_proc import (
    collect_input_files,
    get_ndvi,
    print_las_info,
    save_debug_block_geotiffs,
    save_small_block_plot,
)

DEBUG_SAVE_MAX_BLOCKS = 0
SAVED_DEBUG_BLOCKS = 0
GET_STATS=False

"""
Point cloud feature description (columns in `pc` / `pc_w` arrays)

When a LAS file is read we build a stacked array and then transpose it so
that the final point cloud array has shape (n_points, n_features).

Column index -> name -> units/notes:
0  : X           -> Easting / map X coordinate (meters)
1  : Y           -> Northing / map Y coordinate (meters)
2  : Z           -> Elevation (meters)
3  : classification -> LAS classification code (integer). Examples used in
                       this code: 2=ground, 64=vehicle. Certain classes are
                       filtered out (see `invalid_classes`).
4  : intensity_norm -> intensity normalized by `MAX_I` (unitless, ~0..1)
5  : red_norm     -> red channel scaled by 65536.0 (unitless, ~0..1)
6  : green_norm   -> green channel scaled by 65536.0 (unitless, ~0..1)
7  : blue_norm    -> blue channel scaled by 65536.0 (unitless, ~0..1)
8  : nir_norm     -> NIR channel scaled by 65536.0 (unitless, ~0..1)
9  : ndvi         -> NDVI placeholder (initialized to 0). NDVI is later
                       computed with `get_ndvi(nir, red)` and clipped to
                       [-1, 1].
10 : Distance/HAG -> Height above ground value. The original `data_f.Distance`
                       value is divided by 1000 when building `pc`, so this
                       column represents meters. Later processing normalizes
                       this by `MAX_H` (e.g., `pc_w[:,10] = pc_w[:,10] / MAX_H`).
11 : las_idx_orig  -> original point index (int) from the LAS file.

Note: Inside `split_pointcloud` an extra local index column is appended via
`pc = np.column_stack((pc, np.arange(pc.shape[0])))`. After that step the
transposed `pc` may have an additional final column containing the local
sequential index (so consumers should check array shape if relying on exact
column positions).

This comment block documents how features are arranged and used across the
file's functions (`sample_points`, `preprocess_block`, `add_ground_points`,
etc.).
"""


def main():
    """
    Last version of preporcessing
    All LAS files must have Distance attribute
   
    Output is tensor containing: x,y,z,class,intensity,ndvi,hag,point_id
    """

    parser = argparse.ArgumentParser()
    parser.add_argument('--in_path', type=str, 
                        # default= '/mnt/QPcotLIDev01/LiDAR/Test_TER_Vehicles/Blocs_Edicio_Vehicles',  
                        # default= '/mnt/QPcotLIDev01/LiDAR/Test_TER_Vehicles/Blocs_PerValidacio',  
                        default = '/mnt/lidar_BK/LAZ_L3v1_Backup',
                        # default = '/mnt/QPcotLIDev01/LiDAR/Test_TER_Vehicles/Blocs_L3_Rotondes_Parquings',
                        help='input directory where LAZ files are stored')
    parser.add_argument('--out_path', 
                        # default='/dades/LIDAR/vehicle_detection/TRAIN-TERLIDAR-L3-VEHICLES_filtratUrbaBuffer30m',
                        # default='/dades/LIDAR/vehicle_detection/ROTONDES_PARQUINGS_VEHICLES',
                        default='/mnt/QPcotLIDev01/LiDAR/DL_preproc/INF-VEHICLES_selecEbre_filtratUrbaB30m_f64',
                        type=str,  help='output directory where processed files are stored')
    parser.add_argument('--file_list', type=str, 
                        default='doc_txt/llista_blocs_seleccionats_inferencia.txt',
                        help='optional text file with laz/las file names to process instead of scanning in_path')

    parser.add_argument('--w_size', type=int, default=25, help='window size in meters')
    parser.add_argument('--stride', default=5, type=int, help='overlap window in meters')
    parser.add_argument('--max_height', type=float, default=50.0)
    parser.add_argument('--max_intensity', type=float, default=5000.0)
    parser.add_argument('--num_cpus', type=int, default=16, help='number of CPUs for multiprocessing')
    parser.add_argument('--store_double', action='store_true', help='store tensors as double precision')
    parser.add_argument('--dataset_name', type=str, help='dataset name used in output filenames',
                        default='VEHICLES')
    parser.add_argument('--no_urban_mask',  action='store_true', help='use urban mask for filtering')
    
    args = parser.parse_args()
    start_time = time.time()

    global OUT_PATH, W_SIZE, MAX_Z, MAX_I, STORE_DOUBLE, DATASET_NAME, MAX_N_PTS, NUM_CPUS, MAX_H, STRIDE, NO_URBAN_MASK
    NO_URBAN_MASK = args.no_urban_mask
    NUM_CPUS = args.num_cpus
    STORE_DOUBLE = args.store_double
    DATASET_NAME = args.dataset_name
    OUT_PATH = args.out_path
    DATASET_NAME = OUT_PATH.split('/')[-1]
    W_SIZE = args.w_size
    MAX_H = args.max_height
    MAX_I = args.max_intensity
    STRIDE = W_SIZE - args.stride

    if args.file_list:
        file_list_path = args.file_list
        if not os.path.isabs(file_list_path):
            if os.path.exists(file_list_path):
                file_list_path = os.path.abspath(file_list_path)
            else:
                file_list_path = os.path.abspath(os.path.join(SCRIPT_DIR, '..', file_list_path))

        files = []
        with open(file_list_path, 'r') as file_handle:
            for line in file_handle:
                file_name = line.strip()
                if not file_name:
                    continue
                files.append(os.path.join(args.in_path, file_name))
    else:
        files = collect_input_files(args.in_path)

    logging.info(f'DATASET_NAME: {DATASET_NAME}')
    logging.info(f'STORE_DOUBLE: {STORE_DOUBLE}')
    logging.info(f'NO_URBAN_MASK: {NO_URBAN_MASK}')
    logging.info(f'OVERLAP: {args.stride} m. moving {STRIDE} m.')
    logging.info(f'CPUS: {args.num_cpus}')
    logging.info(f'Input path: {args.in_path}')
    logging.info(f'Output path: {args.out_path}')
    logging.info(f'Num of files: {len(files)}')

    if not os.path.exists(args.out_path):
        os.makedirs(args.out_path)

    files = sorted(files)

    # Multiprocessing
    parallel_proc(files, num_cpus=NUM_CPUS)
    # for file in tqdm(files):
        # split_pointcloud(file)

    print("--- Dataset preprocessing time: %s h ---" % (round((time.time() - start_time) / 3600, 3)))

    ####################################################################################################################################


def parallel_proc(files_list, num_cpus):
    p = multiprocessing.Pool(processes=num_cpus)
    results = []
    with tqdm(total=len(files_list)) as pbar:
        for result in p.imap_unordered(split_pointcloud, files_list):
            results.append(result)
            pbar.update(1)  # Update progress bar for each completed task
    p.close()
    p.join()
    
    # Save histogram to CSV
    if GET_STATS:
        save_histogram_csv(results, filename=f'points_histogram_filtered_urbanBuffer30m_{DATASET_NAME}')


def save_histogram_csv(results, filename='points_histogram_filtered_urban_HAG50m'):
    """
    Save histogram of points per block per LAS file to CSV.
    
    :param results: list of dictionaries with histogram data from each LAS file
    """
    
    if not results or all(r is None for r in results):
        logging.info("No histogram data to save")
        return
    
    csv_path = os.path.join('data_proc/out_csv', filename + '.csv')
    
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = [
            'las_file',
            'las_extension',
            'block_id',
            'n_points',
            'points_added',
            'status',
            'has_vehicle',
            'n_ground_points',
            'n_vehicle_points',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            if result is None:
                continue
            for row in result:
                writer.writerow(row)
    
    logging.info(f"Histogram saved to {csv_path}")


def save_point_block(pc_w, file_name):
    out_file_name = os.path.join(OUT_PATH, file_name)

    if STORE_DOUBLE:
        torch.save(torch.DoubleTensor(pc_w), out_file_name + '.pt')
    else:
        torch.save(torch.FloatTensor(pc_w), out_file_name + '.pt')


def preprocess_block(pc_w, f_name='', block_name=''):
    """Preprocess a single spatial block and decide whether to save it.

    The function filters out blocks that are too small, logs and plots tiny
    vehicle-heavy blocks, normalizes height and NDVI for blocks that continue,
    and optionally augments sparse blocks with ground points until they reach
    the target size.

    Args:
        pc_w: Block point cloud with feature columns.
        f_name: Source LAS file name used for logging and plot naming.
        block_name: Window identifier used for plot naming.

    Returns:
        Tuple containing the processed block, point count, points added,
        status string, save flag, and vehicle-block flag.
    """

    car_indices = np.where(pc_w[:, 3] == 64.)
    vehicle_flag = car_indices[0].size > 6
    n_points = pc_w.shape[0]

    # discard blocks with too few points
    if n_points < 1200:
        # if car_indices[0].size > 15:
            # logging.warning(f"Block has {n_points} points and {car_indices[0].size} class VEHICLE points.")
            # save_small_block_plot(pc_w, f_name, block_name, car_indices[0].size)
        return pc_w, n_points, 0, 'skipped_too_few', False, vehicle_flag
    
    # if there are fewer than 20 ground points discard block and no bridges (class 17) either
    if np.sum(pc_w[:, 3] == 2.) < 20 and not (pc_w[:, 3] == 17.).any():
        if car_indices[0].size > 15:
            logging.warning(f"Block has {n_points} points, fewer than 20 ground points, and {car_indices[0].size} class VEHICLE points.")
            # save_small_block_plot(pc_w, f_name, block_name, car_indices[0].size)
        return pc_w, n_points, 0, 'skipped_no_ground', False, vehicle_flag

    # filter out points with invalid height
    pc_w = pc_w[pc_w[:, 10] <= MAX_H]
    # normalize HAG to [0,1] using MAX_H
    pc_w[:, 10] = pc_w[:, 10] / MAX_H
    pc_w = pc_w[pc_w[:, 10] >= 0]
    
    pc_w[:, 9] = np.clip(get_ndvi(pc_w[:, 8], pc_w[:, 5]), -1, 1.0)

    # If a block contains too few class 64 points, relabel them to class 1.
    if len(car_indices[0]) < 6:
        pc_w[car_indices, 3] = 1.
    
    if n_points < 4096:
        pc_w_augmented, points_added = add_ground_points(pc_w, target_points=4096)
        if points_added > 0:
            return pc_w_augmented, pc_w_augmented.shape[0], points_added, 'augmented', True, vehicle_flag
        return pc_w, n_points, 0, 'skipped_no_ground', False, vehicle_flag

    return pc_w, n_points, 0, 'saved', True, vehicle_flag



def sample_points(pc, ground_keep_ratio=0.7, distance_threshold=7.0, distance_keep_ratio=0.3):
    """
    Downsample points based on class and distance criteria.
    
    - Keep only 70% of class 2 points
    - Keep only 30% of points with Distance > 7m
    
    :param pc: point cloud array (shape: [n_points, 12])
    :param ground_keep_ratio: ratio of points to keep for class 2 (default: 0.7)
    :param distance_threshold: distance threshold in meters (default: 7.0)
    :param distance_keep_ratio: ratio of points to keep beyond distance threshold (default: 0.3)
    :return: downsampled point cloud
    """
    
    # Identify ground points to downsample (class 2)
    class_mask = pc[:, 3] == 2
    distance_mask = pc[:, 10] > distance_threshold  # Distance > 7m
    
    # Combined mask for points that need downsampling
    downsample_mask = class_mask | distance_mask
    
    # Points that won't be downsampled
    keep_mask = ~downsample_mask
    
    # Downsample class 2
    class_indices = np.where(class_mask)[0]
    if len(class_indices) > 0:
        n_keep_class = max(1, int(len(class_indices) * ground_keep_ratio))
        class_keep_indices = np.random.choice(class_indices, size=n_keep_class, replace=False)
    else:
        class_keep_indices = np.array([], dtype=int)
    
    # Downsample points with Distance > 7m
    distance_indices = np.where(distance_mask & ~class_mask)[0]  # Exclude already sampled classes
    if len(distance_indices) > 0:
        n_keep_distance = max(1, int(len(distance_indices) * distance_keep_ratio))
        distance_keep_indices = np.random.choice(distance_indices, size=n_keep_distance, replace=False)
    else:
        distance_keep_indices = np.array([], dtype=int)
    
    # Combine: keep all points that don't need downsampling + sampled points from downsampling
    final_indices = np.concatenate([
        np.where(keep_mask)[0].astype(int),
        class_keep_indices.astype(int),
        distance_keep_indices.astype(int)
    ])
    
    pc_sampled = pc[final_indices]
    
    # logging.info(f"Sampling: {len(pc)} -> {len(pc_sampled)} points "
    #              f"(class 2: {len(class_keep_indices)}/{len(class_indices)}, "
    #              f"distance>{distance_threshold}m: {len(distance_keep_indices)}/{len(distance_indices)})")
    
    return pc_sampled


def add_ground_points(pc_w, target_points=4096):
    """
    Add ground points (class 2) to reach target number of points.
    
    :param pc_w: point cloud block array (shape: [n_points, n_features])
    :param target_points: target number of points (default: 4096)
    :return: augmented point cloud block and number of points added
    """
    current_points = pc_w.shape[0]
    n_points_to_add = target_points - current_points
    
    if n_points_to_add <= 0:
        return pc_w, 0
    
    # Get ground points (class 2) from the block
    ground_mask = pc_w[:, 3] == 2
    ground_indices = np.where(ground_mask)[0]
    
    if len(ground_indices) == 0:
        # logging.warning(f"No ground points (class 2) available to add. Block has {current_points} points.")
        return pc_w, 0
    
    # Randomly sample ground points with replacement
    sampled_indices = np.random.choice(ground_indices, size=n_points_to_add, replace=True)
    points_to_add = pc_w[sampled_indices]
    
    # Concatenate original points with added points
    pc_w_augmented = np.vstack((pc_w, points_to_add))
    
    return pc_w_augmented, n_points_to_add


def split_pointcloud(f):
    """
    1 - Sample ground 70% (class 2)
      - sample 30% points Distance > 7m.
    2 - Split point cloud into windows of size W_SIZE.
    3 - Add HAG and NDVI
    4 - Count points per block and add ground points if necessary
       - If block has < 2000 points: skip block
       - If block has 2000-4096 points: add ground points (class 2) to reach 4096
       - If block has >= 4096 points: save as is

    :param f: file path
    :return: list of histogram records for this LAS file
    """

    global SAVED_DEBUG_BLOCKS
    f_name = os.path.splitext(os.path.basename(f))[0]
    data_f = laspy.read(f)
    # print_las_info(data_f, f)
    
    las_info_files = []
    # mask_path='/mnt/QPcotLIDev01/LiDAR/mascara_cobertes_cotxes.tif'
    mask_path='/mnt/QPcotLIDev01/LiDAR/mascara_cobertes_cotxes_buffer30.tif' # mascara + buffer 30m

    # check file is not empty
    if len(data_f.x) > 0:
        try:
            pc = np.vstack((data_f.x,
                            data_f.y,
                            data_f.z,
                            data_f.classification,  # 3
                            data_f.intensity / MAX_I,  # 4
                            data_f.red / 65536.0,  # 5
                            data_f.green / 65536.0,  # 6
                            data_f.blue / 65536.0,  # 7
                            data_f.nir / 65536.0,  # 8
                            np.zeros(len(data_f.x)),  # 9  NDVI
                            data_f.Distance / 1000  # 10  HAG
                            ))
        except AttributeError as e:
            print(e)
            print(f)
            return las_info_files
        
        pc = pc.transpose()

        # Filter unwanted classes
        invalid_classes = {7, 9, 18, 135, 12}
        pc = pc[~np.isin(pc[:, 3], list(invalid_classes))]

        # Filter out invalid distance values
        pc = pc[pc[:, 10] >= 0]

        # set points of class 8 to class 2 (ground)
        pc[pc[:, 3] == 8, 3] = 2

        # Apply sampling: keep 70% of class 2 and 30% of points with Distance > 7m
        pc = sample_points(pc, ground_keep_ratio=0.7, distance_threshold=7.0, distance_keep_ratio=0.3)

        if pc.shape[0] == 0:
            print(f"Warning: No valid points found in {f_name}, skipping max/min computation.")
            return las_info_files

        # add column with id based on index
        pc = np.column_stack((pc, np.arange(pc.shape[0])))  # 11 point ID

        pc = pc.transpose()

        i_w = 0
        x_min, y_min = pc[0].min(), pc[1].min()
        x_max, y_max = pc[0].max(), pc[1].max()

        with proc_utils.rasterio.open(mask_path) as src_mask:

            for y in range(round(y_min), round(y_max - (STRIDE-1)), STRIDE):
                
                y_min_W = y 
                y_max_W = y + W_SIZE
                bool_w_y = np.logical_and(pc[1] < y_max_W, pc[1] > y_min_W)
                
                for x in range(round(x_min), round(x_max - (STRIDE-1)), STRIDE):
                    x_min_W = x
                    x_max_W = x + W_SIZE
                    bool_w_x = np.logical_and(pc[0] < (x + W_SIZE), pc[0] > x)

                    bool_w = np.logical_and(bool_w_x, bool_w_y)
                    i_w += 1

                    if NO_URBAN_MASK:
                        mask_ratio_ones=1
                    else:    
                        # comparar amb mascara cobertes, guardar si > 10 % . llegir amb rasterio tros de la finestra per window.
                        window = proc_utils.rasterio.windows.from_bounds(x_min_W, y_min_W, x_max_W, y_max_W, src_mask.transform)
                        mask_chunk = src_mask.read(1, window=window)
                    
                        if mask_chunk.size == 0:
                            logging.warning(f"Mask chunk is empty for block {i_w} in file {f_name}. Skipping block.")
                            continue

                        mask_ratio_ones = np.mean(mask_chunk == 1)

                    if any(bool_w) and mask_ratio_ones > 0.001 : 
                        pc_w = pc[:, bool_w]
                        pc_w = pc_w.transpose()

                        # debug mask
                        if SAVED_DEBUG_BLOCKS < DEBUG_SAVE_MAX_BLOCKS:
                            debug_out_dir = os.path.join(OUT_PATH, 'debug_geotiff_blocks')
                            save_debug_block_geotiffs(pc_w, mask_chunk, window, src_mask, f_name, i_w, debug_out_dir)
                            SAVED_DEBUG_BLOCKS += 1

                        pc_w, n_points, points_added, status, save_block, is_vehicle_block = preprocess_block(
                            pc_w, f_name=f_name, block_name=f'w{i_w}'
                        )

                        if GET_STATS:
                            # Count number of points per class
                            n_ground_points = int(np.sum(pc_w[:, 3] == 2.0))
                            n_vehicle_points = int(np.sum(pc_w[:, 3] == 64.0))
                        
                            # Record in histogram
                            las_info_files.append({
                                'las_file': f_name,
                                'block_id': f'w{i_w}',
                                'n_points': n_points,
                                'points_added': points_added,
                                'status': status,
                                'has_vehicle': n_vehicle_points > 0,
                                'n_ground_points': n_ground_points,
                                'n_vehicle_points': n_vehicle_points,
                            })
                            # logging.info(f"Block {save_block}, Status: {status}, Points: {n_points}, Added: {points_added}")
                        
                        # Save the block if it meets criteria
                        if save_block:
                            file_prefix = 'vehicle_' if is_vehicle_block else 'pc_'
                            fileName = file_prefix + DATASET_NAME + '_' + f_name + '_w' + str(i_w)

                            # keep only x,y,z,class,intensity,ndvi,hag,point_id
                            pc_w = np.hstack((pc_w[:, :5], pc_w[:, 9:])) 
                            save_point_block(pc_w, fileName)
    
    return las_info_files


if __name__ == '__main__':
    main()



