import argparse
import os.path
import time
import torch
import sys
import logging
import os
import json
import numpy as np
import glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.datasets import CAT3SamplingDataset
from src.models.pointnet2_sem_seg import PointNet2
from utils.utils import *
from utils.utils_plot import *
from utils.get_metrics import *
import torch.nn.functional as F
from src.config import *
from sklearn.metrics import confusion_matrix
import csv
import matplotlib.pyplot as plt

N_CLASSES = 5
VOTES = 3
N_SAMPLES = 32 # KNN samplings of a point cloud
MIN_PTS_TOWER = 20
global DATASET, DEVICE

def test(output_dir,
         number_of_workers,
         model,
         list_files,
         n_points,
         plot_objects=False,
         plot_errors=False,
         n_pts_tower=None):
    
    if n_pts_tower is None:
        n_pts_tower = []
    
    # net to eval mode
    model = model.eval()

    # counters
    count_uncertain = 0
    count_sure_pc = 0

    # Initialize dataset
    test_dataset = CAT3SamplingDataset(task='segmentation',
                                       n_points=n_points,
                                       files=list_files,
                                       return_coord=False,
                                       keep_labels=True,
                                       remove_classes=[], # ADD CLASSES TO REMOVE
                                       )
    # Datalaoders (Reverted to original setup without custom_collate_fn)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=1,
                                                  shuffle=False,
                                                  num_workers=number_of_workers,
                                                  drop_last=False,
                                                  pin_memory=True)

    # Accumulate predictions across the entire tile
    all_subtile_preds = []
    all_subtile_targets = []
    all_subtile_ids = []

    with torch.no_grad():
        for i, data in enumerate(progressbar(test_dataloader, )):

            pointcloud, targets, file_name, ids, n_o_points = data  
            ids = ids.squeeze(0).cpu().to(torch.int64)
            ids_ini = ids.clone()

            file_name = file_name[0].split('/')[-1].split('.')[0]  
            targets = targets.view(-1).cpu()

            pc = pointcloud.squeeze(0).to(DEVICE)  
            
            dims = pc.shape[2]
            dupli = False
            knn_smpl = False

            # Create a dynamically sized tracking matrix mapping IDs to local indices for the subtile
            local_ids_unique, _ = torch.unique(ids_ini)
            local_preds_tile = torch.zeros((local_ids_unique.size(0), N_CLASSES), dtype=torch.int64, device='cpu')

            # Pre-calculate integer value of n_o_points safely
            n_o_points_int = int(n_o_points.item()) if isinstance(n_o_points, torch.Tensor) else int(n_o_points)

            for v in range(VOTES):
                if knn_smpl:
                    if len(uncertain_ids) <= 1:
                        count_sure_pc += 1
                        knn_smpl=False
                        break
                    else:
                        count_uncertain += 1

                        ids_unique = ids[:n_o_points_int]
                        pc = pc[:n_o_points_int]
                        if len(uncertain_ids) > ids_unique.shape[0]:
                            print(f'len(uncertain_ids) > ids_unique.shape[0]. Uncertain ids len: {len(uncertain_ids)}')
                            break
                        mask = torch.isin(
                            ids_unique,
                            torch.tensor(list(uncertain_ids), dtype=ids_unique.dtype, device=ids_unique.device),
                            assume_unique=True,
                        )

                        if 1 < mask.sum() < n_points/4:
                            knn_indices = knn_exp_prob(pc, mask, n_points=8000, num_samples=N_SAMPLES, use_z=True).cpu()
                            pc = torch.unsqueeze(pc, 0)

                            selected_indices = [knn_indices[i] for i in range(N_SAMPLES)]
                            pc = torch.cat([pc[:, index.to(pc.device), :] for index in selected_indices], dim=0)
                            ids = torch.cat([ids[index] for index in selected_indices], dim=0)  
                        else:
                            pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_points)  

                elif v == 1:
                    pc = pc[:n_o_points_int, :]  
                    ids = ids[:n_o_points_int]
                    pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_points)  
                
                elif v == 2:
                    break

                # transpose for model
                pc = pc.transpose(2, 1)

                # get logits from model
                preds, _ = model(pc)  
                preds = preds.contiguous().view(-1, N_CLASSES)

                # get predictions
                preds = F.softmax(preds, dim=1).data.max(1)[1]
                preds = preds.view(-1).to(dtype=torch.int64)  

                pc = pc.transpose(1, 2)
                pc = pc.view(-1, dims)  

                # one hot encoding
                preds_1hot = torch.nn.functional.one_hot(preds.cpu(), num_classes=N_CLASSES).to(torch.int64)  

                # Map current IDs to local tile indices and update voting matrix
                idx_positions = torch.searchsorted(local_ids_unique, ids.cpu())
                local_preds_tile.scatter_add_(0, idx_positions.unsqueeze(1).expand(-1, N_CLASSES), preds_1hot)

                if knn_smpl:
                    break

                elif v == 0:
                    if pc.shape[0] == n_points:
                        break
                    pc = pc[:n_o_points_int, :]  
                    ids_unique = ids[:n_o_points_int]

                elif v == 1 or dupli:
                    local_idx_positions = torch.searchsorted(local_ids_unique, ids.cpu())
                    unique_classes_per_row = np.count_nonzero(local_preds_tile[local_idx_positions][:, 1:].numpy(), axis=1)

                    uncertain_ids = set(ids.numpy()[np.where(unique_classes_per_row > 1)[0]])
                    knn_smpl = True
                    dupli = False
                    v = 1

            # Evaluate strictly flattened arrays
            eval_ids = ids_ini[:n_o_points_int].view(-1)
            eval_idx_positions = torch.searchsorted(local_ids_unique, eval_ids)
            subtile_preds = torch.argmax(local_preds_tile[eval_idx_positions], dim=1).cpu().numpy()
            subtile_targets = targets.cpu().numpy()[:n_o_points_int]

            all_subtile_preds.append(subtile_preds)
            all_subtile_targets.append(subtile_targets)
            all_subtile_ids.append(eval_ids.cpu().numpy())

            if 1 not in subtile_targets:
                num_predicted_tower = (subtile_preds == 1).sum()
                n_pts_tower.append(int(num_predicted_tower))

            del preds, pc, local_preds_tile
            torch.cuda.empty_cache()

    # Consolidate overall metrics directly using standard list aggregation 
    if len(all_subtile_ids) == 0:
        return np.array([]), np.array([]), np.array([]), n_pts_tower

    point_ids_all = np.concatenate(all_subtile_ids)
    targets_all = np.concatenate(all_subtile_targets)
    preds_all = np.concatenate(all_subtile_preds)

    # Flatten out redundant points across sub-tiles
    point_ids, inverse = np.unique(point_ids_all, return_inverse=True)
    first_occurrence = np.unique(point_ids_all, return_index=True)[1]
    final_labels_tile = targets_all[first_occurrence]

    # Resolve final global votes for this tile
    pred_votes = np.zeros((len(point_ids), N_CLASSES), dtype=np.int64)
    np.add.at(pred_votes, (inverse, preds_all), 1)
    final_class_tile = pred_votes.argmax(axis=1)

    print(f'count_sure_pc: {count_sure_pc}')
    print(f'count_uncertain: {count_uncertain}')

    return final_labels_tile, final_class_tile, point_ids, n_pts_tower


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str,
                        default='src/results/towers/test_metrics',
                        help='output directory')
    parser.add_argument('--n_workers', type=int, default=4, help='number of workers for the dataloader')
    parser.add_argument('--n_points', type=int, default=4096, help='number of points per point cloud')
    parser.add_argument('--model_checkpoint', type=str,
                        default='/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/src/checkpoints/best_towers/0630-1401_tow_e136.pth',
                        help='models checkpoint path')
    parser.add_argument('--paths_list_files', type=str,
                        default='train_test_files/Lv3Train_towers_80x80_augm6')
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')

    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG,
                        datefmt='%Y-%m-%d %H:%M:%S')
    
    start_time = time.time()
    
    DEVICE = args.device
    logging.info(f'DEVICE: {DEVICE}')
    logging.info(f"VOTES: {VOTES}")

    path_list_files = args.paths_list_files
    path_list_files_abs = resolve_project_path(path_list_files, PROJECT_ROOT)

    if not os.path.isdir(path_list_files_abs):
        raise FileNotFoundError(
            f"Split directory not found: {path_list_files_abs}. "
            f"Original argument: {path_list_files}. cwd: {os.getcwd()}"
        )
    test_files_path = os.path.join(path_list_files_abs, 'test_files.txt')
    
    with open(test_files_path, 'r') as f:
        test_files = f.read().splitlines()

    DATASET = 'TOWERS'
    logging.info(f'DATASET: {DATASET}')

    model_checkpoint_abs = resolve_project_path(args.model_checkpoint, PROJECT_ROOT)
    model, MODEL_NAME = load_model(model_checkpoint_abs, N_CLASSES, n_feat=N_FEATURES_TOWERS, device=DEVICE, return_name=True)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    output_dir_abs = args.output_dir

    with open(os.path.join(output_dir_abs, 'IoU-results-prod-ixID-%s.csv' % MODEL_NAME), 'a') as fid:
        writer = csv.writer(fid)
        writer.writerow(["Tile", "Ground IoU", "Tower IoU", "Lines IoU", "Surrounding IoU", "Wind Turbine IoU", "Mean IoU"])
    
        # Robustly calculate the directory to prevent invalid global matches
        in_path = os.path.dirname(test_files[0]) 

        tiles = list(set([path_f.split('_')[-2].split('.')[0] for path_f in test_files]))
        logging.info(f"Number of tiles: {len(tiles)}")
        tiles.sort()

        dataset = f'{MODEL_NAME}_{DATASET}'
        print(f"Model name: {dataset}")
        print(f"Tiles: {tiles}")
        n_pts_tower=[]

        targets_global = np.empty(0, dtype=int)
        preds_global = np.empty(0, dtype=int)

        for tile in tiles:
            print(f'--------- TILE: {tile} --------- ')  

            sub_test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

            targets_arr, preds_arr, n_data, n_pts_tower = test(args.output_dir,
                                                                args.n_workers,
                                                                model,
                                                                sub_test_files,
                                                                args.n_points,
                                                                n_pts_tower=n_pts_tower)
            if len(n_data) == 0:
                continue
                
            if targets_arr.size:
                targets_global = np.concatenate([targets_global, targets_arr])
                preds_global = np.concatenate([preds_global, preds_arr])

            try:
                unique_t, counts_t = np.unique(targets_arr, return_counts=True)
                unique_p, counts_p = np.unique(preds_arr, return_counts=True)
                logging.info(f"Tile {tile} targets count: {dict(zip(unique_t.tolist(), counts_t.tolist()))}")
                logging.info(f"Tile {tile} preds   count: {dict(zip(unique_p.tolist(), counts_p.tolist()))}")
                
            except Exception as e:
                logging.warning(f"Could not compute per-tile distribution for {tile}: {e}")

            iou = {
                'ground': get_iou_np(targets_arr, preds_arr, 0),
                'tower': get_iou_np(targets_arr, preds_arr, 1),
                'lines': get_iou_np(targets_arr, preds_arr, 2),
                'surr': get_iou_np(targets_arr, preds_arr, 3),
                'wind_turbine': get_iou_np(targets_arr, preds_arr, 4),
            }

            iou_arr = [iou['tower'], iou['surr'], iou['wind_turbine'], iou['lines']]
            mean_iou = np.nanmean(iou_arr)
            logging.info(f"Tile {tile} IoUs: {iou}, Mean IoU: {mean_iou}")

            writer.writerow([tile, iou['ground'], iou['tower'], iou['lines'], iou['surr'], iou['wind_turbine'], mean_iou])

        if targets_global.size:
            try:
                logging.info(f"Global targets size: {targets_global.size}")
                logging.info(f"Global preds size: {preds_global.size}")
                logging.info(f"Global targets bincount: {np.bincount(targets_global, minlength=N_CLASSES)}")
                logging.info(f"Global preds   bincount: {np.bincount(preds_global, minlength=N_CLASSES)}")
            except Exception as e:
                logging.warning(f"Error computing global bincounts: {e}")

            cm = confusion_matrix(targets_global, preds_global)
            print(f'confusion matrix: \n{cm}\n')
            with open(os.path.join(args.output_dir, 'confusion_matrix_' + dataset + '.txt'), 'w') as filehandle:
                json.dump(cm.tolist(), filehandle)

            global_prec, global_rec = precision_recall_for_class(targets_global, preds_global, 1)
            global_prec = global_prec * 100 if not np.isnan(global_prec) else global_prec
            global_rec = global_rec * 100 if not np.isnan(global_rec) else global_rec
            logging.info(f"Global towers precision: {global_prec}, recall: {global_rec}")
        else:
            logging.warning('No predictions collected; confusion matrix not written.')

        time_min = round((time.time() - start_time) / 60, 3)
        logging.info("--- TOTAL TIME: %s min ---" % str(time_min))