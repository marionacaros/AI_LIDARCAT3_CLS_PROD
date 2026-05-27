import argparse
import os.path
import time
import numpy as np
import torch
import sys
import logging

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.datasets import vehiclesSamplingDataset
from src.models.pointnet2_sem_seg import PointNet2
from utils.utils import *
from utils.utils_plot import *
from utils.get_metrics import *
from prettytable import PrettyTable
import torch.nn.functional as F
from src.config import *
import csv

torch.multiprocessing.set_sharing_strategy('file_system')


def test(output_dir,
         number_of_workers,
         model,
         batch_size,
         list_files,
         n_points,
         store=True,
         plot_objects=False,
         device='cuda'):
    
    model = model.eval()
    torch.backends.cudnn.benchmark = True  # Enable cuDNN auto-tuning for faster inference

    cuda_mem = 0
    MAX_ID = 500_000_000

    # Initialize dataset
    test_dataset = vehiclesSamplingDataset(task='segmentation',
                                            n_points=n_points,
                                            files=list_files,
                                            fixed_num_points=True,
                                            return_coord=False,
                                            remove_classes=[], # ADD CLASSES TO REMOVE
                                            max_id = MAX_ID,
                                            hag_log_alpha=HAG_LOG_ALPHA,)
    
    # DataLoader with pin_memory for faster host-to-device transfer
    test_dataloader = torch.utils.data.DataLoader(  test_dataset,
                                                    batch_size=batch_size,
                                                    shuffle=False,
                                                    num_workers=number_of_workers,
                                                    drop_last=False,
                                                    pin_memory=True)

    preds_tile = torch.zeros((MAX_ID, 5), dtype=torch.int64)  
    obj_tile = np.empty((0, 4), dtype=np.float64)
    counts = {
        'vehicles': 0,
        'towers': 0,
        'windturbines': 0,
        'uncertain': 0,
        'sure_pc': 0,
        'no_voting_8k': 0,
    }

    with torch.no_grad():  # Globally disable gradient computation
        for i, data in enumerate(progressbar(test_dataloader)):
            
            pointcloud, labels_ini, file_name, ids, xyz = data
            
            point_ids = ids.cpu().to(torch.int64).view(-1).numpy()
            
            file_name = file_name[0].split('/')[-1].split('.')[0]

            pc = pointcloud.to(device)
            dims = pc.shape[2]
            pc = pc.transpose(2, 1) # [batch, 4096, 11] -> [batch, 11, 4096]
            
            # get logits from model
            preds, _ = model(pc)  # [batch, n_points, n_classes]

            # get predictions
            class_dim = 2
            preds = F.softmax(preds, dim=class_dim).argmax(dim=class_dim)  # [batch, n_points]

            # ----------------- postprocessing functions -----------------------------------
            preds = apply_ground_postprocess(preds, pc, feature_index=8)  # feature_index=8 corresponds to is_ground in the input features

            preds = rm_small_vehicle_preds(preds, min_vehicle_points=MIN_PTS_OBJ)

            preds = rm_vehicles_above_threshold(preds, pc, threshold=0.08)  # Adjust threshold as needed based on validation results
            # ------------------------------------------------------------------------------
         
            # one hot encoding
            preds_1hot = torch.nn.functional.one_hot(preds, num_classes=N_CLASSES).to(torch.int64)  # [batch, n_points, classes]

            # count points per class in each sub-tile
            points_per_class = preds_1hot.sum(dim=1)

            # Update the preds_tile matrix
            ids_flat = ids.to(torch.int64).view(-1)
            preds_1hot_flat = preds_1hot.view(-1, N_CLASSES).cpu()
            preds_tile.scatter_add_(0, ids_flat.unsqueeze(1).expand(-1, N_CLASSES), preds_1hot_flat)


            # ---------------------------------- end voting loop --------------------------------------------------------
            # For each sub-tile:

            #TODO If no target object is found in any sample of batch skip
            # if points_per_class[1] < MIN_PTS_OBJ and points_per_class[2] < MIN_PTS_OBJ and points_per_class[4] < MIN_PTS_OBJ:
                # continue

            # Get majority class for each point
            preds_block = torch.argmax(preds_tile[point_ids,:], dim=1).numpy() # [n_points]
                
            xyz_block = np.concatenate((xyz[:, :3], np.expand_dims(preds_block, axis=1).astype(float)), axis=1)  # [n_points, 4]
            
            # get points of class vehicle
            xyz_block = xyz_block[xyz_block[:, 3] == 1]

            # store objects points into tensor of tile
            obj_tile = np.concatenate((obj_tile, xyz_block), axis=0)

            del preds, pc
            torch.cuda.empty_cache()

            # add objects to counters
            counts['vehicles'] += (points_per_class[:, 1] > MIN_PTS_OBJ).sum().item()

    # check if there enough points of target class in the tile
    n_found_points = obj_tile.shape[0]

    if n_found_points >= MIN_PTS_STORE:
        # Sort array based on the first column (id)
        obj_tile = obj_tile[obj_tile[:, 0].argsort()]
        # Drop duplicates based on the first column
        unique_indices = np.unique(obj_tile[:, 0], return_index=True)[1]

        if len(unique_indices) < MIN_PTS_STORE:
            return None, counts
        
        # get unique points, remove duplicates
        obj_tile = obj_tile[unique_indices]
        return obj_tile, counts

    else:
        return None, counts

    


####################################################### main #######################################################################################################3

if __name__ == '__main__':
    import cProfile
    import pstats

    profiler = cProfile.Profile()
    profiler.enable()

    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str,
                        default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/SEL300',
                        default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/VEHICLES_INFERENCE',
                        help='output directory')
    parser.add_argument('--n_workers', type=int, default=8, help='number of workers for the dataloader')
    parser.add_argument('--n_sampled_p', type=int, default=4096, help='number of points per point cloud')
    parser.add_argument('--model_checkpoint', type=str,
                        default='src/checkpoints/0521-1205log20_228.pth',
                        help='models checkpoint path')
    parser.add_argument('--paths_list_files', type=str,
                        default='train_test_files/terlidar_vehicles_25x25_urbanBuffer30m_augm2')
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')
    parser.add_argument('--batch_size', type=int, default=12, help='batch size for testing')
    
    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG, datefmt='%Y-%m-%d %H:%M:%S')

    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Read data files
    path_list_files = args.paths_list_files
    path_list_files_abs = resolve_project_path(path_list_files)

    if not os.path.isdir(path_list_files_abs):
        raise FileNotFoundError(
            f"Split directory not found: {path_list_files_abs}. "
            f"Original argument: {path_list_files}. cwd: {os.getcwd()}"
        )
    test_files_path = os.path.join(path_list_files_abs, 'test_files.txt')
    
    with open(test_files_path, 'r') as f:
        test_files = f.read().splitlines()
        # /dades/LIDAR/vehicle_detection/TERLIDAR-VEHICLES_filtratUrbaBuffer30m/pc_TER-VEHICLES_438656_ICGC_w3737.pt
    
    DATASET = 'VEHICLES'
    logging.info(f'DATASET: {DATASET}')

    # load model
    model_checkpoint_abs = resolve_project_path(args.model_checkpoint)
    model = load_model(model_checkpoint_abs, N_CLASSES, n_feat=7)
    MODEL_NAME = os.path.basename(model_checkpoint_abs).split(':')[0].split('.')[0]

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # store in csv file 'a' for appending results of different datasets, w+ to create if not exists
    output_dir_abs = resolve_project_path(args.output_dir)
    logging.info(f'SAMPLED POINTS: {args.n_sampled_p}')

    in_path = test_files[0].split('pc_')[0]  # Get the directory path from the first file

    # list of tiles
    tiles = list(set([path_f.split('_')[-3].split('.')[0] for path_f in test_files]))
    logging.info(f"Number of tiles: {len(tiles)}")
    tiles.sort()

    n_tiles=len(tiles)

    logging.info(f"Number of tiles after filtering: {n_tiles}")

    # Initialize empty arrays
    preds_arr = np.empty(0, dtype=int)

    dataset = MODEL_NAME + '_' + DATASET
    logging.info(f"Dataset config: {dataset}\n")

    with open(os.path.join(args.output_dir, 'results_counts.csv'), mode='w+', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['tile', 'time', 'points_tower', 'points_lines', 'points_windturbines', 'num_towers_detected', 'num_windturbines_detected'])

    for i, tile in enumerate(tiles[27+31:]):
        # print(f'--------- TILE: {tile} --------- ')  
        prev_time = time.time()
        found_obj = False
        test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

        # infer class predictions
        xyz_tile, counts = test(args.output_dir,
                                args.n_workers,
                                model,
                                batch_size=args.batch_size,
                                test_files=test_files,
                                n_points=args.n_sampled_p,
                                store=True,
                                plot_objects=False,
                                device=args.device   
                                )
        
        if xyz_tile is not None:
            # store las
            out_filename = tile + '.las'
            store_las(xyz_tile, args.output_dir, out_filename)
            found_obj=True

        # tile name, time, len(test_files), counts uncertain, sure_pc, no_voting_8k, found_obj
        print(f"{tile} {i}/{n_tiles}, proc. time: {round((time.time() - prev_time) / 60, 3)}, num. test files: {len(test_files)}, {counts['uncertain']}, {counts['sure_pc']}, {counts['no_voting_8k']}, found obj: {found_obj}")

        if found_obj:
            # store csv with tile name, time, num. points
            with open(os.path.join(args.output_dir, 'results_counts.csv'), mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([tile, round((time.time() - prev_time) / 60, 3), len(xyz_tile[xyz_tile[:,3]==1]), len(xyz_tile[xyz_tile[:,3]==2]),len(xyz_tile[xyz_tile[:,3]==4]), counts['towers'], counts['windturbines']])

    time_min = round((time.time() - start_time) / 60, 3)
    print("--- TOTAL TIME: %s min ---" % str(time_min))
    logging.info(f"--- TOTAL TIME: {time_min} min ---")

    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative').print_stats(20)  # Print top 20 slowest functions
    stats.dump_stats('log/profile_results.prof')
    stats.dump_stats('log/profile_results.txt')