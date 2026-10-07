import argparse
import os.path
import time
import numpy as np
import torch
import sys
import logging
from scipy.spatial import cKDTree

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


global DATASET, DEVICE


def get_next_csv_path(output_dir, filename):
    """Return a filename that does not already exist, adding _vN before the extension."""
    candidate = os.path.join(output_dir, filename)
    if not os.path.exists(candidate):
        return candidate

    stem, ext = os.path.splitext(filename)
    version = 2
    while True:
        candidate = os.path.join(output_dir, f'{stem}_v{version}{ext}')
        if not os.path.exists(candidate):
            return candidate
        version += 1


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
        'lines': 0,
        'uncertain_pts': []
    }
    MAX_ID = 500_000_000

    # Initialize dataset
    test_dataset = CAT3SamplingDataset(
        n_points=n_sampled_p,
        files=list_files,
        return_coord=store,
        keep_labels=True,
        filtered_paths_file=None,
        max_n_points=MAX_DENSE_PC_POINTS,
        # remove_classes=[6, 76, 77, 135, 12] TODO UNCOMMENT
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

    preds_tile = torch.zeros((MAX_ID, N_CLASSES), dtype=torch.int64, device='cpu')  
    obj_tile = np.empty((0, N_CLASSES - 1), dtype=np.float64)

    with torch.no_grad():  # Globally disable gradient computation
        for i, data in enumerate(test_dataloader):
            
            pointcloud, labels_ini, file_name, ids, n_o_points, xyz = data

            # skip very dense clouds (all forest, no target objects) to bound the batch size of the forward pass
            if n_o_points.item() > MAX_DENSE_PC_POINTS:
                logging.warning(f'SKIPPED {file_name[0]} with {n_o_points.item()} points (> {MAX_DENSE_PC_POINTS})')
                continue

            ids = ids.squeeze(0).to(dtype=torch.int64, device='cpu')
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
                ids2 = ids2.to(dtype=torch.int64, device='cpu')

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
                        ids_unique_gpu = ids_unique.to(pc.device)
                        ids = torch.cat([ids_unique_gpu[index] for index in selected_indices], dim=0).cpu()  # [tensor]
                    else:
                        # get points with random samplings
                        pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_sampled_p)  # [n_samplings, n_sampled_p, D]
                        ids = ids.cpu()

                elif v == 1:
                    # get unique points
                    pc = pc[:n_o_points, :]  # [n_sampled_p, 8]
                    ids = ids[:n_o_points]
                    # get points with random samplings
                    pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_sampled_p)  # [n_samplings, n_sampled_p, dims]
                    ids = ids.cpu()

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
                    preds_all = preds
                    preds_plot = preds_all[:n_sampled_p]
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
                preds_1hot = torch.nn.functional.one_hot(preds, num_classes=N_CLASSES).to(torch.int64).cpu()  # [n_points, classes]

                # check if any of the classes different from 4 has < MIN_POINTS_OBJ
                points_per_class = preds_1hot.sum(dim=0).numpy()
                if points_per_class[1] < MIN_PTS_TOWER and points_per_class[2] < MIN_PTS_LINE and points_per_class[3] < MIN_PTS_WINDTURBINE:
                    break
                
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
                    unique_classes_per_row = torch.count_nonzero(preds_tile[ids][:, 1:], dim=1).numpy()

                    # Find indices of rows with non-unique classes
                    uncertain_ids = set(ids[unique_classes_per_row > 1].numpy())
                    knn_smpl = True
                    dupli = False
                    v = 1

            # ---------------------------------- end voting loop --------------------------------------------------------
            # For each 80x80 sub-tile:

            # If no target object is found skip
            if points_per_class[1] < MIN_PTS_TOWER and points_per_class[2] < MIN_PTS_LINE and points_per_class[3] < MIN_PTS_WINDTURBINE:
                continue

            # Get majority class from voting
            preds_block = torch.argmax(preds_tile[ids_ini[:n_o_points], :], dim=1).numpy() # [n_points]
            xyz_block = xyz[:n_o_points, :]
            
            # Refine predictions
            if points_per_class[2] > MIN_PTS_LINE:
                preds_block = refine(xyz_block, preds_block, clase_objetivo=2, iteraciones=2, radio_asignacion=0.5) # recuperar punts de linia
            if points_per_class[1] > MIN_PTS_TOWER:
                preds_block = refine(xyz_block, preds_block, clase_objetivo=1, iteraciones=1, radio_asignacion=1) # recuperar punts de torre
            if points_per_class[3] > MIN_PTS_WINDTURBINE:
                preds_block = refine(xyz_block, preds_block, clase_objetivo=3, iteraciones=1, radio_asignacion=1) # recuperar punts de turbinas

            # # If a class does not have enough support, collapse it back to the default class.
            # class_min_points = {
            #     1: MIN_PTS_TOWER,
            #     2: MIN_PTS_LINE,
            #     3: MIN_PTS_WINDTURBINE,
            # }
            # for class_id, min_points in class_min_points.items():
            #     if points_per_class[class_id] < min_points:
            #         preds_block[preds_block == class_id] = 4
            # --------------------------------------------------------------------------------------------------------------------------
            # If a class does not have enough support, collapse it back to the default class.
            class_ids = np.array([1, 2, 3], dtype=np.int64)
            min_points = np.array([MIN_PTS_TOWER, MIN_PTS_LINE, MIN_PTS_WINDTURBINE], dtype=np.int64)
            unsupported_classes = class_ids[points_per_class[class_ids] < min_points]
            if unsupported_classes.size > 0:
                preds_block[np.isin(preds_block, unsupported_classes)] = 4
                
            xyz_block = np.concatenate((xyz_block[:, :3], np.expand_dims(preds_block, axis=1).astype(float)), axis=1)  # [n_points, 4]
            
            # get points different from DEFAULT CLASS 4 AND GROUND 0
            xyz_block = xyz_block[xyz_block[:, 3] != 0]
            xyz_block = xyz_block[xyz_block[:, 3] != 4]

            # store object points into tensor of tile
            obj_tile = np.concatenate((obj_tile, xyz_block), axis=0)

            del preds, pc
            torch.cuda.empty_cache()

            # add objects to counters
            if points_per_class[1] > MIN_PTS_TOWER:
                counts['towers'] += 1
            if points_per_class[3] > MIN_PTS_WINDTURBINE:
                counts['windturbines'] += 1
            if points_per_class[2] > MIN_PTS_LINE:
                counts['lines'] += 1

    # check if there enough points to store the tile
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

    
def refine(xyz, preds, clase_objetivo=2, iteraciones=1, radio_asignacion=1.0):
    """
    Refinar la clasificación de una clase específica en una nube de puntos, evitando modificar puntos en el suelo.

    xyz: np.array de shape (N, 3) con coordenadas XYZ 
    preds: np.array de shape (N,) con etiquetas de clase.
    clase_objetivo: La clase a corregir (ej. 2 para torres eléctricas, 1 para líneas, etc.).
    iteraciones: número de veces que se repite la asignación.
    radio_asignacion: Radio (en metros) para buscar vecinos.

    Retorna:
    - labels: etiquetas refinadas
    """
    for _ in range(iteraciones):
        # Filtrar puntos de la clase objetivo
        mask_clase_objetivo = preds == clase_objetivo
        puntos_clase = xyz[mask_clase_objetivo]

        if puntos_clase.shape[0] == 0:
            return preds  # No hay puntos de la clase objetivo para procesar

        # Construir un KDTree con los puntos de la clase objetivo detectados
        kdtree = cKDTree(puntos_clase)

        # Filtrar puntos que cumplen con la altura mínima , no pertenecen a la clase objetivo y son de la clase default
        mask_candidatos = preds != clase_objetivo
        # mask_default_pts = xyz[:,3] != 12. # solapament
        # mask_candidatos = mask_no_objetivo & mask_default_pts

        # Buscar vecinos en el radio permitido para los puntos candidatos
        puntos_candidatos = xyz[mask_candidatos]
        vecinos_idx = kdtree.query_ball_point(puntos_candidatos, r=radio_asignacion)

        # Reasignar etiquetas para los puntos con vecinos en la clase objetivo
        indices_candidatos = np.where(mask_candidatos)[0]
        for i, vecinos in zip(indices_candidatos, vecinos_idx):
            if len(vecinos) > 0:
                preds[i] = clase_objetivo

    return preds

####################################################### main #######################################################################################################3

if __name__ == '__main__':
    # import cProfile
    # import pstats

    # profiler = cProfile.Profile()
    # profiler.enable()

    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str,
                        default='/mnt/QPcotLIDev01/LiDAR/DL_predictions/INFER_EbreAll/torres_linies_molins',
                        help='output directory')
    
    parser.add_argument('--in_path', type=str,
                        default='/dades/LIDAR/towers_detection/INFER_EbreSelec_80x80_s14_p8k_f64',
                        help='path to the dataset')
    
    parser.add_argument('--n_workers', type=int, default=1, help='number of workers for the dataloader')
    parser.add_argument('--n_sampled_p', type=int, default=8000, help='number of points per point cloud') #TODO Comparar resultats amb 2048
    parser.add_argument('--model_checkpoint', type=str,
                        default='src/checkpoints/best_towers/0716-0955_tow_e297_iou76.pth',
                        help='models checkpoint path')
    
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')
    parser.add_argument('--dataset_name', type=str, default='LIDARCAT3-EBRE', help='name of the dataset')
    parser.add_argument('--start_tile_index', type=int, default=0,
                        help='index of the first tile to process in the sorted tile list (useful to resume inference)')

    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG,
                        datefmt='%Y-%m-%d %H:%M:%S')

    # load model
    model = load_model(args.model_checkpoint, N_CLASSES, N_FEATURES_TOWERS, device=args.device)
    MODEL_NAME = args.model_checkpoint.split('/')[-1].split(':')[0].split('.')[0]
    filter_file= '' #'*ETOHpt303527' 

    # create output directory with name of model
    # args.output_dir = os.path.join(args.output_dir, 'infer_m'+ MODEL_NAME)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    in_path = args.in_path
    logging.info(f'INPUT DATASET PATH: {args.in_path}')
    logging.info(f'OUTPUT DIRECTORY: {args.output_dir}')
    logging.info(f'SAMPLED POINTS: {args.n_sampled_p}')
    logging.info(f'APPLIED FILTER: {filter_file}')
    logging.info(f"Votes: {VOTES}")

    test_files =  glob.glob(os.path.join(in_path, filter_file + '*.pt'))  # todo filter las file
    
        
    logging.info(f'DATASET: {args.dataset_name}')
    logging.info(f'DEVICE: {args.device}')

    # list of tiles
    tiles = list(set([path_f.split('_')[-2].split('.')[0] for path_f in test_files]))
    logging.info(f"Number of tiles: {len(tiles)}")
    
    # filter_out = []
    # tiles = [tile for tile in tiles if tile not in filter_out]  # Exclude tiles in filter_out

    tiles.sort()

    if args.start_tile_index < 0:
        raise ValueError("--start_tile_index must be >= 0")
    if args.start_tile_index >= len(tiles):
        logging.warning(f"Starting tile index {args.start_tile_index} is out of range for {len(tiles)} tiles. No inference will run.")
        raise SystemExit(0)

    tiles = tiles[args.start_tile_index:]
    n_tiles = len(tiles)
    logging.info(f"Starting inference from tile index: {args.start_tile_index}")
    logging.info(f"Number of tiles after filtering and offset: {n_tiles}")

    # Initialize empty arrays
    preds_arr = np.empty(0, dtype=int)

    dataset = 'knn_s' + str(N_SAMPLES) + '_' + str(args.n_sampled_p) + '_' + MODEL_NAME + '_' + args.dataset_name
    logging.info(f"Dataset config: {dataset}\n")

    results_counts_name = 'results_counts_' + dataset + '.csv'
    results_counts_path = get_next_csv_path(args.output_dir, results_counts_name)
    logging.info(f"Results CSV will be saved to: {results_counts_path}")

    with open(results_counts_path, mode='w+', newline='') as file:
                writer = csv.writer(file, delimiter=';')
                writer.writerow(['tile', 'time', 'points_tower', 'points_lines', 'points_windturbines', 'num_towers_detected', 'num_lines_detected', 'num_windturbines_detected'])

    for i, tile in enumerate(tiles):
        # print(f'--------- TILE: {tile} --------- ')  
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
            store_las(xyz_tile, args.output_dir, out_filename, las_version="1.4")
            found_obj=True

        # tile name, time, len(test_files), counts uncertain, sure_pc, no_voting_4k, found_obj
        if found_obj:
            print(f"{tile} {i}/{n_tiles}, proc. time: {round((time.time() - prev_time) / 60, 3)}, num. test files: {len(test_files)}, {counts['uncertain']}, {counts['sure_pc']}, {counts['no_voting']}, found obj: {found_obj}")

        if found_obj:
            # store csv with tile name, time, num. points
            with open(results_counts_path, mode='a', newline='') as file:
                writer = csv.writer(file, delimiter=';')
                writer.writerow([tile, round((time.time() - prev_time) / 60, 3), len(xyz_tile[xyz_tile[:,3]==1]), len(xyz_tile[xyz_tile[:,3]==2]),len(xyz_tile[xyz_tile[:,3]==3]), counts['towers'], counts['lines'], counts['windturbines']])

    time_min = round((time.time() - start_time) / 60, 3)
    print("--- TOTAL TIME: %s min ---" % str(time_min))
    logging.info(f"--- TOTAL TIME: {time_min} min ---")

    # profiler.disable()
    # stats = pstats.Stats(profiler)
    # stats.sort_stats('cumulative').print_stats(20)  # Print top 20 slowest functions
    # stats.dump_stats('log/profile_results.prof')
    # stats.dump_stats('log/profile_results.txt')