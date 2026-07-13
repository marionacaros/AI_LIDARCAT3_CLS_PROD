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

torch.multiprocessing.set_sharing_strategy('file_system')

from src.datasets import CAT3SamplingDataset
from src.models.pointnet2_sem_seg import *
from src.config import *
from utils.utils import *
from utils.get_metrics import *
from utils.utils_plot import plot_pc_tensorboard

from utils.utils import *
from utils.utils_plot import *
from utils.get_metrics import *
import torch.nn.functional as F
from src.config import *
import csv

random.seed(4)
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                    level=logging.INFO,
                    datefmt='%Y-%m-%d %H:%M:%S')

N_CLASSES = 5
VOTES = 3
N_SAMPLES = 32  # KNN samples
MIN_PTS_STORE = 100
MIN_PTS_OBJ = 50
MIN_POINTS_WINDTURBINE=500
MIN_UNCERTAIN_PTS = 10
global DATASET, DEVICE


def test(output_dir,
         number_of_workers,
         model,
         list_files,
         n_sampled_p,
         store=True,
         plot_objects=False,
         store_filtered_paths_file='train_test_files/infer_towers_EbreSelec_filtered_files.txt',
         device='cuda'):
    
    model = model.eval()
    torch.backends.cudnn.benchmark = True  # Enable cuDNN auto-tuning for faster inference

    # counters
    counts = {
        'uncertain': 0,
        'sure_pc': 0,
        'no_voting': 0,
        'towers': 0,
        'windturbines': 0,
        'uncertain_pts': []
    }
    MAX_ID = 500_000_000

    # Initialize dataset
    test_dataset = CAT3SamplingDataset(
        n_points=n_sampled_p,
        files=list_files,
        return_coord=store,
        keep_labels=True,
        filtered_paths_file=store_filtered_paths_file,
        remove_classes=[6, 76, 77, 135, 12]
        )
    
    # DataLoader with pin_memory for faster host-to-device transfer
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=number_of_workers,
        drop_last=False,
        pin_memory=True
    )

    preds_tile = torch.zeros((MAX_ID, N_CLASSES), dtype=torch.int64)  
    obj_tile = np.empty((0, 4), dtype=np.float64)

    with torch.no_grad():  # Globally disable gradient computation
        for i, data in enumerate(progressbar(test_dataloader)):
            
            pointcloud, labels_ini, file_name, ids, n_o_points, xyz = data
            
            ids = ids.squeeze(0).cpu().to(torch.int64)
            ids_ini = ids.clone()
            
            xyz = xyz.squeeze(0).numpy()  # Shape: [n_samples, n_points, 3]
            # xyz = xyz.reshape(-1, xyz.shape[-1])  # Flatten to [n_samples*n_points, 3]
            labels_ini = labels_ini.T[:n_o_points, :]
            # xyz = np.concatenate((xyz, labels_ini), axis=1)

            pc = pointcloud.squeeze(0).to(device)
            dims = pc.shape[2]
            dupli = False
            knn_smpl = False

            if n_sampled_p < pc.shape[0] * pc.shape[1] < N_SAMPLES * n_sampled_p:
                # duplicate points with different samplings
                pc2, ids2, perm_ix = get_sampled_sequence(pc.view(-1, dims), ids_ini, n_sampled_p)
                pc = torch.cat((pc, pc2), dim=0)
                ids = torch.cat((ids_ini, ids2), dim=0)
                dupli = True
                knn_smpl=False
            else:
                ids = ids_ini

            for v in range(VOTES):
                # v=2
                if knn_smpl and v == 2: 
                    # print(f'VOTE: {v} SHAPE: {pc.shape}')

                    # get points with higher uncertainty. if all True -> no uncertainty
                    if len(uncertain_ids) <= MIN_UNCERTAIN_PTS:
                        counts['sure_pc'] += 1
                        knn_smpl=False
                        break
                    counts['uncertain'] += 1

                    # Create a boolean mask with selected_ids
                    ids_unique = ids[:n_o_points]
                    pc = pc[:n_o_points]

                    mask = torch.isin(ids_unique, torch.tensor(list(uncertain_ids), dtype=ids_unique.dtype), assume_unique=True)

                    # check if less than 25% of points are uncertain to do KNN sampling
                    if 1 < mask.sum() < n_sampled_p / 4:

                        # Uncertainty sampling
                        knn_indices = knn_exp_prob(pc, mask, n_points=n_sampled_p, num_samples=N_SAMPLES, use_z=True).cpu().numpy()
                        # Add a batch dimension to pc
                        pc = torch.unsqueeze(pc, 0)  # .to(device)

                        # concatenate selected indices
                        selected_indices = [knn_indices[i] for i in range(N_SAMPLES)]
                        pc = torch.cat([pc[:, index, :] for index in selected_indices], dim=0)
                        ids = torch.cat([ids_unique[index] for index in selected_indices], dim=0)  # [tensor]
                    else:
                        # get points with random samplings
                        pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_sampled_p)  # [n_samplings, n_sampled_p, D]

                elif v == 1:
                    # get unique points
                    pc = pc[:n_o_points, :]  # [n_sampled_p, 8]
                    ids = ids[:n_o_points]
                    # get points with random samplings
                    pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_sampled_p)  # [n_samplings, n_sampled_p, dims]

                # transpose for model
                pc = pc.transpose(2, 1)

                # get logits from model
                preds, _ = model(pc)  # [batch, dims, n_points]
                preds = preds.contiguous().view(-1, N_CLASSES)

                # get predictions
                preds = F.softmax(preds, dim=1).data.max(1)[1]
                preds = preds.view(-1).to(dtype=torch.int64).cpu()  # [n_points]

                pc = pc.transpose(1, 2).view(-1, dims)  # [n_points, dims] [32000, 7]

                # plot predictions
                if plot_objects:
                    indices_xyz = find_indices_in_tensors(ids[:n_o_points], ids_ini[:n_o_points])
                    preds_all = preds.cpu()
                    preds_plot = preds_all[:n_sampled_p]
                    # plot_two_pointclouds(xyz[indices_xyz,:],
                    #                         pc_2=pc[:n_sampled_p, :].cpu().numpy(),
                    #                         labels=preds_all[:n_o_points],
                    #                         labels_2=preds_1,
                    #                         name=file_name + f'prova_v{v}',
                    #                         path_plot=os.path.join(output_dir, 'plots', 'preds'),
                    #                         point_size=2)

                    fname_0 = file_name[0].split('/')[-1].split('.')[0]
                    plot_pc_tensorboard(xyz[indices_xyz,:],
                            labels_left=preds_plot, 
                            tag=fname_0, 
                            step=0,
                            classes=N_CLASSES, 
                            model_name='infer',
                            directory='src/runs/figures/infer_towers',
                            title_left='Predictions', 
                            title_right=None)

                # one hot encoding
                preds_1hot = torch.nn.functional.one_hot(preds, num_classes=N_CLASSES).to(torch.int64)  # [n_points, classes]

                # check if any of the classes different from 3 has < MIN_POINTS_OBJ
                points_per_class = preds_1hot.sum(dim=0).numpy()
                if points_per_class[1] < MIN_PTS_OBJ and points_per_class[2] < MIN_PTS_OBJ and points_per_class[4] < MIN_PTS_OBJ:
                    break
                
                # ids = ids.view(-1)  # Ensure 1D
                # Update the preds_tile matrix 
                preds_tile.scatter_add_(0, ids.unsqueeze(1).expand(-1, N_CLASSES), preds_1hot)

                if knn_smpl:
                    break

                elif v == 0:
                    # Check if there are only 8k points
                    if pc.shape[0] == n_sampled_p:
                        counts['no_voting'] += 1
                        break
                    # get unique points and unique ids
                    pc = pc[:n_o_points, :]  # [n_sampled_p, 8]
                    ids_unique = ids[:n_o_points]

                elif v == 1 or dupli:
                    # get rows of ids and obtain if there are any votes that are different within those ids
                    # extract rows corresponding to specific_ids and calculate the number of unique classes per row
                    unique_classes_per_row = np.count_nonzero(preds_tile[ids][:, 1:], axis=1)

                    # Find indices of rows with non-unique classes
                    uncertain_ids = set(ids.numpy()[np.where(unique_classes_per_row > 1)[0]])
                    knn_smpl = True
                    dupli = False
                    v = 1

            # ---------------------------------- end voting loop --------------------------------------------------------
            # For each 80x80 sub-tile:

            # If no target object is found skip
            if points_per_class[1] < MIN_PTS_OBJ and points_per_class[2] < MIN_PTS_OBJ and points_per_class[4] < MIN_PTS_OBJ:
                continue

            # Get majority class from voting
            preds_block = torch.argmax(preds_tile[ids_ini[:n_o_points].numpy(),:], dim=1).numpy() # [n_points]
            
            # Refine predictions
            if points_per_class[1] > MIN_PTS_OBJ:
                preds_block = refine(xyz, preds_block, clase_objetivo=2, iteraciones=2, radio_asignacion=0.5) # recuperar punts de linia
            if points_per_class[2] > MIN_PTS_OBJ:
                preds_block = refine(xyz, preds_block, clase_objetivo=1, iteraciones=1, radio_asignacion=1) # recuperar punts de torre
                
            xyz_block = np.concatenate((xyz[:, :3], np.expand_dims(preds_block, axis=1).astype(float)), axis=1)  # [n_points, 4]
            # get points different from class 3 and 0
            xyz_block = xyz_block[xyz_block[:, 3] != 0]
            xyz_block = xyz_block[xyz_block[:, 3] != 3]

            # store objects points into tensor of tile
            obj_tile = np.concatenate((obj_tile, xyz_block), axis=0)

            del preds, pc
            torch.cuda.empty_cache()

            # add objects to counters
            if points_per_class[1] > MIN_PTS_OBJ:
                counts['towers'] += 1
            if points_per_class[4] > MIN_PTS_OBJ:
                counts['windturbines'] += 1

    # check if there enough points of target class (e.g. power lines) in the tile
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
                        # default='/home/m.caros/work/3DSemanticSegmentation/src/results/test_metrics/knn_test_results',
                        # default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/Z31/seg_04-07_noRoofc12_192',
                        # default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/Z31/seg_04-07_noRoofc12_192_v3',
                        default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/INFER_EbreSelec',
                        help='output directory')
    parser.add_argument('--in_path', type=str,
                        default='/dades/LIDAR/towers_detection/infer_selec',
                        help='path to the dataset')
    
    parser.add_argument('--n_workers', type=int, default=1, help='number of workers for the dataloader')
    parser.add_argument('--n_sampled_p', type=int, default=4096, help='number of points per point cloud') #TODO Comparar resultats amb 2048
    parser.add_argument('--model_checkpoint', type=str,
                        default='src/checkpoints/0630-1401_tow_e136.pth',
                        help='models checkpoint path')
    
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')
    
    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG,
                        datefmt='%Y-%m-%d %H:%M:%S')
    logging.info(f"Votes: {VOTES}")

    # load model
    model = load_model(args.model_checkpoint, N_CLASSES, N_FEATURES_TOWERS, device=args.device)
    MODEL_NAME = args.model_checkpoint.split('/')[-1].split(':')[0]
    filter_file= '' #'*ETOHpt303527' 

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    in_path = args.in_path
    logging.info(f'------------------------------------')
    logging.info(f'INPUT DATASET PATH: {args.in_path}')
    logging.info(f'OUTPUT DIRECTORY: {args.output_dir}')
    logging.info(f'SAMPLED POINTS: {args.n_sampled_p}')
    logging.info(f'APPLIED FILTER: {filter_file}')
    test_files =  glob.glob(os.path.join(in_path, filter_file + '*.pt'))  # todo filter las file
    
    DATASET = in_path.split('/')[-1]
    logging.info(f'DATASET: {DATASET}')
    logging.info(f'DEVICE: {args.device}')

    # list of tiles
    tiles = list(set([path_f.split('_')[-2].split('.')[0] for path_f in test_files]))
    logging.info(f"Number of tiles: {len(tiles)}")
    
    # filter_out = []
    # tiles = [tile for tile in tiles if tile not in filter_out]  # Exclude tiles in filter_out

    tiles.sort()

    n_tiles=len(tiles)
    logging.info(f"Number of tiles after filtering: {n_tiles}")

    # Initialize empty arrays
    preds_arr = np.empty(0, dtype=int)

    dataset = 'knn_' + str(N_SAMPLES) + 's_4k' + MODEL_NAME + '_' + DATASET
    logging.info(f"Dataset config: {dataset}\n")

    with open(os.path.join(args.output_dir, 'results_counts_inferEbre.csv'), mode='w+', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['tile', 'time', 'points_tower', 'points_lines', 'points_windturbines', 'num_towers_detected', 'num_windturbines_detected'])

    for i, tile in enumerate(tiles):
        print(f'--------- TILE: {tile} --------- ')  
        prev_time = time.time()
        found_obj = False
        test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

        # infer class predictions
        xyz_tile, counts = test(args.output_dir,
                                args.n_workers,
                                model,
                                test_files,
                                args.n_sampled_p,
                                store=True,
                                plot_objects=False,
                                device=args.device   
                                )
        
        if xyz_tile is not None:
            # store las
            out_filename = tile + '.las'
            store_las(xyz_tile, args.output_dir, out_filename)
            found_obj=True

        # tile name, time, len(test_files), counts uncertain, sure_pc, no_voting_4k, found_obj
        print(f"{tile} {i}/{n_tiles}, proc. time: {round((time.time() - prev_time) / 60, 3)}, num. test files: {len(test_files)}, {counts['uncertain']}, {counts['sure_pc']}, {counts['no_voting']}, found obj: {found_obj}")

        if found_obj:
            # store csv with tile name, time, num. points
            with open(os.path.join(args.output_dir, 'results_counts_inferEbre.csv'), mode='a', newline='') as file:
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