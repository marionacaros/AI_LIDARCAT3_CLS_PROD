import argparse
import os.path
import time
import numpy as np
import torch
import sys
import logging
from tqdm import tqdm 

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.datasets import vehiclesSamplingDataset
from utils.utils import *
from utils.utils_plot import *
from utils.get_metrics import *
import torch.nn.functional as F
from src.config import *
import csv

torch.multiprocessing.set_sharing_strategy('file_system')


def get_versioned_output_path(output_dir, base_name):
    output_path = os.path.join(output_dir, base_name)

    if not os.path.exists(output_path):
        return output_path

    name, ext = os.path.splitext(base_name)
    version = 2

    while True:
        versioned_path = os.path.join(output_dir, f"{name}_v{version}{ext}")
        if not os.path.exists(versioned_path):
            return versioned_path
        version += 1


def infer(
         number_of_workers,
         model,
         batch_size,
         list_files,
         n_points,
         plot_objects=False,
         device='cuda',
         hag_thresh=5.):
    
    model = model.eval()
    torch.backends.cudnn.benchmark = True  # Enable cuDNN auto-tuning for faster inference

    # Initialize dataset
    test_dataset = vehiclesSamplingDataset(task='segmentation',
                                            n_points=n_points,
                                            files=list_files,
                                            fixed_num_points=True,
                                            return_coord=True,
                                            remove_classes=[135.], # ADD CLASSES TO REMOVE
                                            max_id = MAX_ID,
                                            hag_log_alpha=HAG_LOG_ALPHA,)
    
    # DataLoader with pin_memory for faster host-to-device transfer
    test_dataloader = torch.utils.data.DataLoader(  test_dataset,
                                                    batch_size=batch_size,
                                                    shuffle=False,
                                                    num_workers=number_of_workers,
                                                    drop_last=False,
                                                    pin_memory=True)

    obj_tile = np.empty((0, 5), dtype=np.float64)
    counts = {
        'vehicles': 0,
    }
    ids_all = []
    preds_all = []
    xyz_all = []

    with torch.no_grad():  # Globally disable gradient computation
        for i, data in enumerate(test_dataloader):
            
            pointcloud, labels_ini, file_name, ids, xyz = data
            
            file_name = file_name[0].split('/')[-1].split('.')[0]

            pc = pointcloud.to(device, non_blocking=True) # we leave z out
            pc = pc.transpose(2, 1) # [batch, 4096, 11] -> [batch, 11, 4096]
            
            # get logits from model
            preds, _ = model(pc)  # [batch, n_points, n_classes]

            # get predictions
            class_dim = 2
            preds = F.softmax(preds, dim=class_dim).argmax(dim=class_dim)  # [batch, n_points]

            # ----------------- postprocessing functions -----------------------------------
            preds = apply_ground_postprocess(preds, pc, feature_index=5)  # feature_index=5 corresponds to is_ground in the input features

            preds = rm_small_vehicle_preds(preds, min_vehicle_points=MIN_PTS_VEHICLE)

            preds = rm_vehicles_above_threshold(preds, pc, threshold=hag_thresh, max_hag=50.)  # Adjust threshold as needed based on validation results
            # ------------------------------------------------------------------------------
         
            # one hot encoding
            preds_1hot = torch.nn.functional.one_hot(preds, num_classes=N_CLASSES).to(torch.int64)  # [batch, n_points, classes]

            # count points per class in each sub-tile
            points_per_class = preds_1hot.sum(dim=1)

            # Move to CPU but DO NOT convert to numpy yet
            ids_flat = ids.to(torch.int64).view(-1).cpu()
            preds_flat = preds.view(-1).cpu()
            
            if torch.is_tensor(xyz):
                # Slice [:, :3] BEFORE moving to CPU to save PCIe bandwidth
                xyz_flat = xyz.view(-1, xyz.shape[-1])[:, :3].cpu()
            else:
                # If xyz is already a numpy array from the dataloader
                xyz_flat = torch.tensor(xyz.reshape(-1, xyz.shape[-1])[:, :3])

            ids_all.append(ids_flat)
            preds_all.append(preds_flat)
            xyz_all.append(xyz_flat)


            #TODO If no target object is found in any sample of batch skip
            # if points_per_class[1] < MIN_PTS_OBJ and points_per_class[2] < MIN_PTS_OBJ and points_per_class[4] < MIN_PTS_OBJ:
                # continue

            # del preds, pc

            # add objects to counters
            counts['vehicles'] += (points_per_class[:, 1] > MIN_PTS_VEHICLE).sum().item()

    if ids_all:
        # Concatenate using PyTorch, then convert to numpy ONCE at the very end
        ids_all = torch.cat(ids_all).numpy()
        preds_all = torch.cat(preds_all).numpy()
        xyz_all = torch.cat(xyz_all, dim=0).numpy()

        unique_ids, inverse = np.unique(ids_all, return_inverse=True)
        first_occurrence = np.unique(ids_all, return_index=True)[1]
        xyz_unique = xyz_all[first_occurrence]

        pred_votes = np.zeros((len(unique_ids), N_CLASSES), dtype=np.int64)
        np.add.at(pred_votes, (inverse, preds_all), 1)
        preds_block = pred_votes.argmax(axis=1)

        xyz_block = np.concatenate(
            (unique_ids[:, np.newaxis], xyz_unique[:, :3], np.expand_dims(preds_block, axis=1).astype(float)),
            axis=1,
        )
        obj_tile = xyz_block[xyz_block[:, 4] == 1]

    # check if there enough points of target class in the tile
    n_found_points = obj_tile.shape[0]

    if n_found_points >= MIN_PTS_VEHICLE:
        # Sort array based on the first column (id)
        obj_tile = obj_tile[obj_tile[:, 0].argsort()]
        # Drop duplicates based on the first column
        unique_indices = np.unique(obj_tile[:, 0], return_index=True)[1]

        if len(unique_indices) < MIN_PTS_VEHICLE:
            return None, counts
        
        # get unique points, remove duplicates
        obj_tile = obj_tile[unique_indices]
        return obj_tile, counts

    else:
        return None, counts

    


####################################################### main #######################################################################################################3

if __name__ == '__main__':

    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--in_path', type=str,
                        default='/mnt/QPcotLIDev01/LiDAR/DL_preproc/INF-VEHICLES_selecEbre_filtratUrbaB30m_f64')
    
    parser.add_argument('--output_dir', type=str, help='output directory',
                        # default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/VEHICLES_INFERENCE/infer_modelv2_thresh5m_LASv14',
                        default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/INFER_EbreSelec/vehicles_v2',
                        )
    parser.add_argument('--n_workers', type=int, default=0, help='number of workers for the dataloader')
    parser.add_argument('--n_sampled_p', type=int, default=4096, help='number of points per point cloud')
    parser.add_argument('--model_checkpoint', type=str, help='model checkpoint path',
                        default='src/checkpoints/best_vehicles/0702-1439all.pth')
    
    parser.add_argument('--paths_list_files', type=str,
                        # default='train_test_files/terlidar_vehicles_25x25_urbanBuffer30m_augm2')
                        # default='train_test_files/infer_vehicles_25x25_urbanBuffer30m')
                        default=None)
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for testing')
    parser.add_argument('--HAG_threshold', type=int, default=5, help='threshold for HAG filtering of vehicles')
    parser.add_argument('--las_version', type=str, default='1.4', help='LAS version for output file (1.2 or 1.4)')
    parser.add_argument('--dataset_name', type=str, default='LIDARCAT3-EBRE', help='name of the dataset')
    parser.add_argument('--start_tile_index', type=int, default=0,
                        help='index of the first tile to process in the sorted tile list (useful to resume inference)')

    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.WARNING, datefmt='%Y-%m-%d %H:%M:%S', force=True)
    
    # load model
    model_checkpoint_abs = resolve_project_path(args.model_checkpoint, PROJECT_ROOT)
    model = load_model(model_checkpoint_abs, N_CLASSES, n_feat=N_FEATURES, device=args.device)
    MODEL_NAME = os.path.basename(model_checkpoint_abs).split(':')[0].split('.')[0]
    
    # create output directory with name of model
    # args.output_dir = os.path.join(args.output_dir, 'infer_m'+ MODEL_NAME)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Read data files
    path_list_files = args.paths_list_files

    if path_list_files is None:
        # get files with glob from in_path
        test_files = glob.glob(os.path.join(args.in_path, '*.pt'))

    else:
        path_list_files_abs = resolve_project_path(path_list_files, PROJECT_ROOT)

        test_files_path = os.path.join(path_list_files_abs, 'test_files.txt')
        
        with open(test_files_path, 'r') as f:
            test_files = f.read().splitlines()
            # /dades/LIDAR/vehicle_detection/TERLIDAR-VEHICLES_filtratUrbaBuffer30m/pc_TERLIDAR-VEHICLES_filtratUrbaBuffer30m_438652_ICGC_w804.pt
            # /dades/LIDAR/vehicle_detection/INFERENCIA-VEHICLES_filtratUrbaBuffer30m/pc_INFERENCIA-VEHICLES_filtratUrbaBuffer30m_L3v1ETOHca423577_w1856.pt
    
    DATASET = args.dataset_name
    logging.info(f'Dataset: {DATASET}')

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    output_dir_abs = args.output_dir

    in_path = test_files[0].split('pc_')[0]  # Get the directory path from the first file

    # list of tiles
    tiles = list(set([path_f.split('/')[-1].split('_')[-2] for path_f in test_files]))
    tiles.sort()

    if args.start_tile_index < 0:
        raise ValueError("--start_tile_index must be >= 0")
    if args.start_tile_index >= len(tiles):
        logging.warning(f"Starting tile index {args.start_tile_index} is out of range for {len(tiles)} tiles. No inference will run.")
        raise SystemExit(0)

    tiles = tiles[args.start_tile_index:]
    n_tiles = len(tiles)
    print(f"Starting inference from tile index: {args.start_tile_index}")
    print(f"Number of tiles after filtering and offset: {n_tiles}")
    
    # Initialize empty arrays
    preds_arr = np.empty(0, dtype=int)

    dataset = MODEL_NAME + '_' + DATASET
    logging.info(f"Dataset config: {dataset}\n")

    results_counts_path = get_versioned_output_path(args.output_dir, 'results_counts.csv')

    with open(results_counts_path, mode='w+', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['tile', 'time', 'points_vehicles', 'points_buildings', 'points_others', 'num_vehicle_subtiles'])

    for i, tile in enumerate(tqdm(tiles)):
        # logging.debug(f'--------- TILE: {tile} --------- ')  
        prev_time = time.time()
        found_obj = False
        test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

        # infer class predictions
        xyz_tile, counts = infer(
                                args.n_workers,
                                model,
                                args.batch_size,
                                device=args.device,   
                                list_files=test_files,
                                n_points=args.n_sampled_p,
                                hag_thresh=args.HAG_threshold,
                                plot_objects=False,
                                )
        
        if xyz_tile is not None:
            # store las
            out_filename = tile + '.las'
            store_las_vehicles(xyz_tile[:, 1:5], args.output_dir, out_filename, out_class=64, las_version=args.las_version)
            found_obj=True

        # tile name, time, len(test_files), vehicle subtiles, found_obj
        logging.info(f"{tile} {i+1}/{n_tiles}, proc. time: {round((time.time() - prev_time) / 60, 3)}, num. test files: {len(test_files)}, vehicle subtiles: {counts['vehicles']}, found obj: {found_obj}")

        if found_obj:
            # store csv with tile name, time, num. points
            with open(results_counts_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([tile, round((time.time() - prev_time) / 60, 3), len(xyz_tile[xyz_tile[:,4]==1]), len(xyz_tile[xyz_tile[:,4]==2]), len(xyz_tile[xyz_tile[:,4]==4]), counts['vehicles']])

    time_min = round((time.time() - start_time) / 60, 3)
    print("--- TOTAL TIME: %s min ---" % str(time_min))
    logging.info(f"--- TOTAL TIME: {time_min} min ---")

    # profiler.disable()
    # stats = pstats.Stats(profiler)
    # stats.sort_stats('cumulative').print_stats(20)  # Print top 20 slowest functions
    # stats.dump_stats('log/profile_results.prof')
    # stats.dump_stats('log/profile_results.txt')