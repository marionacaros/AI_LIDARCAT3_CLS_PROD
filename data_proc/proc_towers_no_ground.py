import argparse
from tqdm import tqdm
import sys
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from utils.utils import *
from utils_proc import collect_input_files
import time
import multiprocessing
import logging

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                    level=logging.INFO,
                    datefmt='%Y-%m-%d %H:%M:%S')

def main():
    """
    Last version of preporcessing
    All LAS files must have Distance attribute
    1 - Remove ground (categories 2, 8, 75) if size > n_points (i.e. 8000)
    2 - Split point cloud into windows of size W_SIZE. (i.e. 80 x 80)
    3 - Add HAG and NDVI
    4 - Remove points of target classes if number of points < 15
    
    Output is tensor containing: x, y, z, class, intensity, ndvi, hag, point_id [n:points, 8]
    dims:
            0: x
            1: y
            2: z
            3: class
            4: intensity
            5: ndvi
            6: hag
            7: point_id
    """

    parser = argparse.ArgumentParser()
    parser.add_argument('--in_path', type=str, help='input directory where LAZ files are stored',
                        # default='/mnt/QPcotLIDev01/LiDAR/ENTRENAMENT_Torres-Linies-Molins_UNIFICAT/LIDARCAT3_Edicioc14-15-68')
                        # default='/mnt/QPcotLIDev01/LiDAR/ENTRENAMENT_Torres-Linies-Molins_UNIFICAT/TER_Edicioc14-15')
                        default='/mnt/lidar_BK/LAZ_L3v1_Backup') # per fer inferencia
    parser.add_argument('--file_list', type=str, 
                        # default='doc_txt/llista_blocs_seleccionats_inferencia.txt',
                        help='optional text file with laz file names to process instead of globbing in_path')
    parser.add_argument('--out_path', type=str,  help='output directory where processed files are stored',
                        # default='/dades/LIDAR/towers_detection/TRAIN_80x80_s10_p8k_f32')
                        # default='/dades/LIDAR/towers_detection/INFER_107EbreSelec_80x80_s10_p8k_f64')
                        # default='/dades/LIDAR/towers_detection/INFER_filtreEdif_107EbreSelec_80x80_s10_p4k_f64')
                        # default='/dades/LIDAR/towers_detection/TRAIN_Ter_80x80_s10_p8k_f32')
                        # default='/mnt/QPcotLIDev01/LiDAR/DL_preproc/LIDARCAT3_TRAIN_NoEdif_618blocs_80x80_s10_p4k_f32')
                        default='/mnt/QPcotLIDev01/LiDAR/DL_preproc/INFER_EbreAll_80x80_s14_p8k_f64')
                        # default='/mnt/QPcotLIDev01/LiDAR/DL_preproc/TRAIN_Ter_NoEdif_80x80_s10_p4k_f32')
    parser.add_argument('--dataset_name', type=str, help='dataset name used in output filenames',
                        default='LIDARCAT3-inferTorres', 
                        # default='TerLiDAR', 
                        # default='LIDARCAT3-selecInferTorres', 
                        )
    parser.add_argument('--store_double', action='store_true', help='store tensors as double precision')

    parser.add_argument('--n_points', type=int, default=4096, help='number of points to sample per window')
    parser.add_argument('--w_size', type=int, default=80)
    parser.add_argument('--stride', type=float, default=65.714) # 80 - 65.714 = 14.286 m overlap
    parser.add_argument('--max_height', type=float, default=200.0)
    parser.add_argument('--max_intensity', type=float, default=5000.0)
    parser.add_argument('--cpus', type=int, default=16, help='number of CPUs for multiprocessing')
    parser.add_argument('--max_n_pts', type=int, default=400000, help='max points for preprocessing')

    args = parser.parse_args()
    start_time = time.time()

    global OUT_PATH, W_SIZE, MAX_Z, MAX_I, STORE_DOUBLE, DATASET_NAME, MAX_N_PTS, NUM_CPUS, N_POINTS, MAX_H, STRIDE
    NUM_CPUS = args.cpus
    STORE_DOUBLE = args.store_double
    DATASET_NAME = args.dataset_name
    MAX_N_PTS = args.max_n_pts
    OUT_PATH = args.out_path
    N_POINTS = args.n_points
    W_SIZE = args.w_size
    MAX_H = args.max_height
    MAX_I = args.max_intensity
    STRIDE = args.stride
    files = []

    if args.file_list:
        with open(args.file_list, 'r') as file_handle:
            for line in file_handle:
                file_name = line.strip()
                if not file_name:
                    continue
                files.append(os.path.join(args.in_path, file_name))
        files = set(files)  # Remove duplicates
    else:
        files = collect_input_files(args.in_path)

    logging.info('----------------------------------------------------------------')
    logging.info(f'DATASET_NAME: {DATASET_NAME}')
    logging.info(f'STORE_DOUBLE: {STORE_DOUBLE}')
    logging.info(f'OVERLAP: {args.w_size - args.stride} m. moving {STRIDE} m.')
    logging.info(f'Num of files: {len(files)}')
    for arg_name, arg_value in vars(args).items():
        logging.info(f'  {arg_name}: {arg_value}')   
    logging.info('----------------------------------------------------------------')

    if not os.path.exists(args.out_path):
        os.makedirs(args.out_path)

    files = sorted(files) # TODO start at  2927/33947

    # Multiprocessing
    parallel_proc(files, num_cpus=NUM_CPUS)
    # for file in tqdm(files):
        # split_pointcloud(file)

    print("--- Dataset preprocessing time: %s h ---" % (round((time.time() - start_time) / 3600, 3)))

    ####################################################################################################################################


def parallel_proc(files_list, num_cpus):
    p = multiprocessing.Pool(processes=num_cpus)
    # Use tqdm with imap_unordered
    with tqdm(total=len(files_list)) as pbar:
        for _ in p.imap_unordered(split_pointcloud, files_list):
            pbar.update(1)  # Update progress bar for each completed task
    p.close()
    p.join()


def get_ndvi(nir, red):
    a = (nir - red)
    b = (nir + red)
    c = np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    return c


def split_pointcloud(f):
    """
    1 - Remove ground (categories 2, 8, 13)
    2 - Split point cloud into windows of size W_SIZE.
    3 - Add HAG and NDVI

    :param f: file path
    """

    f_name = f.split('/')[-1].split('.')[0]  # /mnt/Lidar_M/DEMO_Productes_LIDARCAT3/LAS_def/505679.las

    data_f = laspy.read(f)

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
                            data_f.Distance / 1000,  # 10  HAG
                            ))
        except AttributeError as e:
            print(e)
            print(f)
            return
        pc = pc.transpose()

        if DATASET_NAME=='COSTA':
            # Reduce to 60% of original points
            fraction = 0.6
            sampled_indices = np.random.choice(pc.shape[0], int(pc.shape[0] * fraction), replace=False)
            pc = pc[sampled_indices,:]

        # Filter/Remove unwanted classes
        invalid_classes = {7, 9, 18, 135, 12} # eliminem soroll, aigua , solapament, 
        pc = pc[~np.isin(pc[:, 3], list(invalid_classes))]

        # Filter out invalid distance values
        pc = pc[pc[:, 10] >= 0]

        if pc.shape[0] > 0:  # Verifica que pc tenga datos y la columna 10 exista
            max_distance = pc[:, 10].max()
        else:
            print(f"Warning: No valid points found in {f_name}.")
            max_distance = None
            return

        # Guardar en CSV
        # OUTPUT_CSV = "/dades/LIDAR/towers_detection/Z31_distance_values.csv"
        # with open(OUTPUT_CSV, mode="a", newline="") as file:
            # writer = csv.writer(file)
            # writer.writerow([f_name, min_distance, max_distance, pc[:, 0].min(), pc[:, 0].max(), pc[:, 1].min(), pc[:, 1].max(), pc[:, 2].min(), pc[:, 2].max()])

        # Check max height is above 5 meters
        if max_distance > 5:

            # add column with id based on index
            pc = np.column_stack((pc, np.arange(pc.shape[0])))  # New column as the last one

            # key DEM points to ground
            pc[pc[:, 3] == 8, 3] = 2
            pc[pc[:, 3] == 75, 3] = 2

            pc = pc.transpose()

            i_w = 0
            x_min, y_min = pc[0].min(), pc[1].min()
            x_max, y_max = pc[0].max(), pc[1].max()

            # np.arange allows floating point steps
            for y in np.arange(y_min, y_max - (STRIDE-1), STRIDE):
                bool_w_y = np.logical_and(pc[1] < (y + W_SIZE), pc[1] > y)

                for x in np.arange(x_min, x_max - (STRIDE-1), STRIDE):
                    bool_w_x = np.logical_and(pc[0] < (x + W_SIZE), pc[0] > x)
                    bool_w = np.logical_and(bool_w_x, bool_w_y)
                    i_w += 1

                    if any(bool_w):
                        if pc[:, bool_w].shape[1] >= N_POINTS:  # check size (ground + other)
                            pc_w = pc[:, bool_w]
                            pc_w = pc_w.transpose()

                            # Check window max height is above 5 meters
                            if pc_w[:, 10].max() > 5:

                                # store torch file
                                fileName = 'pc_' + DATASET_NAME + '_' + f_name + '_w' + str(i_w)

                                # count number of points per class
                                unique, counts = np.unique(pc_w[:, 3].astype(int), return_counts=True)
                                dic_counts = dict(zip(unique, counts))

                                # if 35 in dic_counts.keys():
                                    # fileName = 'crane_' + DATASET_NAME + '_' + f_name + '_w' + str(i_w)

                                if 68 in dic_counts.keys():
                                    if dic_counts[68] >= 15:  # check that number of points is >= 15
                                        fileName = 'windturbine_' + DATASET_NAME + '_' + f_name + '_w' + str(i_w)
                                    else:
                                        pc_w = pc_w[:, pc_w[3, :] != 68]

                                elif 15 in dic_counts.keys():
                                    if dic_counts[15] >= 15: 
                                        fileName = 'tower_' + DATASET_NAME + '_' + f_name + '_w' + str(i_w)
                                    else:
                                        pc_w = pc_w[:, pc_w[3, :] != 15]

                                elif 14 in dic_counts.keys():
                                    if dic_counts[14] >= 15:
                                        fileName = 'lines_' + DATASET_NAME + '_' + f_name + '_w' + str(i_w)
                                    else:
                                        pc_w = pc_w[:, pc_w[3, :] != 14]

                                # Check how many points are not ground
                                len_pc = pc_w[pc_w[:, 3] != 2].shape[0]
                                if len_pc > 1000:

                                    pc_w = preprocessing(pc_w, max_h=MAX_H, n_points=N_POINTS, max_points=MAX_N_PTS)  
                                    
                                    # keep only x,y,z,class,intensity,ndvi,hag,point_id
                                    pc_w = np.hstack((pc_w[:, :5], pc_w[:, 9:])) 

                                    if pc_w.shape[0] >= N_POINTS:
                                        out_fileName = os.path.join(OUT_PATH, fileName)
                                        if os.path.exists(out_fileName + '.pt'):
                                            logging.info(f'Skipping existing file: {out_fileName}.pt')
                                            continue

                                        if STORE_DOUBLE:
                                            torch.save(torch.DoubleTensor(pc_w), out_fileName + '.pt')
                                        else:
                                            torch.save(torch.FloatTensor(pc_w), out_fileName + '.pt')


if __name__ == '__main__':
    main()

    
