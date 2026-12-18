import argparse
import os.path
import time
import torch
import sys
import logging
import os
import json
import numpy as np
from tqdm import tqdm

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

global DATASET, DEVICE


def plot_tower_histogram(n_pts_tower, output_dir, plot=True):
    """Saves n_pts_tower to CSV and plots histogram if plot is True."""
    if not n_pts_tower:
        return
        
    # Save n_pts_tower to a CSV file
    csv_path = os.path.join(output_dir, 'n_pts_tower_no_targets_editats.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        # csv_writer.writerow(["Number of Points Predicted as Tower with No Towers in Targets"])
        csv_writer.writerows([[n] for n in n_pts_tower])

    if plot:
        plt.figure(figsize=(10, 6))
        plt.hist(n_pts_tower, bins=200, color='blue', alpha=0.7, log=True)
        plt.xlim(0, 400)
        plt.title('Histogram of Points Predicted as Tower with No Towers in Targets')
        plt.xlabel('Number of Points Predicted as Tower')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'predicted_tower_no_target_histogram.png'))
        plt.close()


def test(output_dir,
         number_of_workers,
         model,
         list_files,
         n_points,
         plot_objects=False,
         plot_errors=False,
         n_pts_tower=[]):
    
    # net to eval mode
    model = model.eval()

    # counters
    count_uncertain = 0
    count_sure_pc = 0
    MAX_ID = 500_000_000

    # Initialize dataset
    test_dataset = CAT3SamplingDataset(task='segmentation',
                                       n_points=n_points,
                                       files=list_files,
                                       return_coord=False,
                                       keep_labels=True,
                                       remove_classes=[6, 76, 77], #TODO ADD CLASSES TO REMOVE
                                       filtered_paths_file='train_test_files/infer_towers_EbreSelec_filtered_files.txt',
                                       )
    # Datalaoders
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=1,
                                                  shuffle=False,
                                                  num_workers=number_of_workers,
                                                  drop_last=False,
                                                  pin_memory=True)

    preds_tile = torch.zeros((MAX_ID, N_CLASSES), dtype=torch.int64)
    labels_tile = np.zeros((MAX_ID, N_CLASSES), dtype=np.int64)

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_dataloader, )):

            pointcloud, targets, file_name, ids, n_o_points, _ = data  # [batch, n_samp, n_sampled_p, dims
            ids = ids.squeeze(0).cpu().to(torch.int64)
            ids_ini = ids.clone()

            file_name = file_name[0].split('/')[-1].split('.')[0]  # pc_B23_ETehpt421601_w212
            # tile = file_name.split('_')[-2]

            targets = targets.view(-1).cpu()
            targets_1hot = torch.nn.functional.one_hot(targets, num_classes=N_CLASSES).numpy()

            pc = pointcloud.squeeze(0).to(DEVICE)  # [n_samp, n_points, dims]
            
            dims = pc.shape[2]
            dupli = False
            knn_smpl = False

            for v in range(VOTES):
                if knn_smpl:
                    # get points with higher uncertainty. if all True -> no uncertainty
                    if len(uncertain_ids) <= 1:
                        count_sure_pc += 1
                        knn_smpl=False
                        break
                    else:
                        count_uncertain += 1

                        # Create a boolean mask with selected_ids
                        ids_unique = ids[:n_o_points]
                        pc = pc[:n_o_points]
                        if len(uncertain_ids) > ids_unique.shape[0]:
                            print(f'len(uncertain_ids) > ids_unique.shape[0]. Uncertain ids len: {len(uncertain_ids)}')
                            break
                        mask = torch.isin(
                            ids_unique,
                            torch.tensor(list(uncertain_ids), dtype=ids_unique.dtype, device=ids_unique.device),
                            assume_unique=True,
                        )

                        # check if less than 25% of points are uncertain to do KNN sampling
                        if 1 < mask.sum() < n_points/4:
                            # pc = pc.to('cpu')  # move to CPU otherwise too much memory in GPU
                            knn_indices = knn_exp_prob(pc, mask, n_points=8000, num_samples=N_SAMPLES, use_z=True).cpu()

                            # Add a batch dimension to pc
                            pc = torch.unsqueeze(pc, 0)  # .to(device)

                            # Use a loop to concatenate the selected indices
                            selected_indices = [knn_indices[i] for i in range(N_SAMPLES)]
                            pc = torch.cat([pc[:, index.to(pc.device), :] for index in selected_indices], dim=0)
                            ids = torch.cat([ids[index] for index in selected_indices], dim=0)  # [tensor]
                        else:
                            # get points with random samplings
                            pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_points)  # [n_samplings, n_sampled_p, D]

                elif v == 1:
                    # get unique points
                    pc = pc[:n_o_points, :]  # [n_sampled_p, 8]
                    ids = ids[:n_o_points]
                    # get points with random samplings
                    pc, ids, perm_ix = get_sampled_sequence(pc, ids_unique, n_points)  # [n_samplings, n_sampled_p, dims]
                
                elif v ==2:
                    print('V=2 break')
                    break

                # transpose for model
                pc = pc.transpose(2, 1)

                # get logits from model
                preds, _ = model(pc)  # [batch, n_class, n_points]
                preds = preds.contiguous().view(-1, N_CLASSES)

                # get predictions
                preds = F.softmax(preds, dim=1).data.max(1)[1]
                preds = preds.view(-1).to(dtype=torch.int64)  # [n_points]

                pc = pc.transpose(1, 2)
                pc = pc.view(-1, dims)  # [n_points, dims] [32000, 7]

                # one hot encoding
                preds_1hot = torch.nn.functional.one_hot(preds.cpu(), num_classes=N_CLASSES).to(torch.int64)  # [points, classes]

                # Update the preds_tile matrix 
                preds_tile.scatter_add_(0, ids.unsqueeze(1).expand(-1, N_CLASSES), preds_1hot)
                # ---------------------------------------------------------------

                if knn_smpl:
                    break

                elif v == 0:
                    # add labels to labels_tile
                    labels_tile[ids_ini] = targets_1hot

                    # Check if there are only 8k points
                    if pc.shape[0] == n_points:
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
            n_o_points_int = int(n_o_points.item())
            targets = targets.cpu().numpy()[:n_o_points_int]

            # Evaluate using voted predictions on unique ids to keep targets/preds aligned.
            eval_ids = ids_ini[:n_o_points_int]
            preds = torch.argmax(preds_tile[eval_ids], dim=1).cpu().numpy()

            # check if there are points predicted as tower but there are no towers in targets
            if 1 not in targets:
                num_predicted_tower = (preds == 1).sum()
                n_pts_tower.append(num_predicted_tower)
            else:
                num_predicted_tower = 0

            # Compute IoU for tower and lines classes
            iou_tower = get_iou_np(targets, preds, 1)
            iou_lines = get_iou_np(targets, preds, 2)

            # Set IoU to -1 if NaN
            iou_tower = -1 if np.isnan(iou_tower) else iou_tower
            iou_lines = -1 if np.isnan(iou_lines) else iou_lines

            del preds, pc
            torch.cuda.empty_cache()

    final_class_tile = torch.argmax(preds_tile, dim=1).numpy()
    labels_tile = np.argmax(labels_tile, axis=1)

    # Find the indices of rows with non-zero values
    mask = (preds_tile != 0).any(dim=1)
    non_zero_ix = torch.where(mask)[0]

    if len(non_zero_ix) > 0:
        # Get only points that went through the model
        final_class_tile=final_class_tile[mask]
        labels_tile=labels_tile[mask]

    # counters
    print(f'count_sure_pc: {count_sure_pc}')
    print(f'count_uncertain: {count_uncertain}')

    # return targets_arr, preds_arr
    return labels_tile, final_class_tile, non_zero_ix, n_pts_tower



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str,
                        default='src/results/towers/test_metrics',
                        help='output directory')
    parser.add_argument('--n_workers', type=int, default=1, help='number of workers for the dataloader')
    parser.add_argument('--n_points', type=int, default=4096, help='number of points per point cloud')
    parser.add_argument('--model_checkpoint', type=str,
                        # default='src/checkpoints/best_towers/0715-1353_tow_e186_iou77.2.pth',
                        # default='src/checkpoints/best_towers/0716-0955_tow_e297_iou76.7.pth', # BEST MODEL
                        default='src/checkpoints/best_towers/0722-1206_towNoEdif_e44_iou78.5.pth',
                        help='models checkpoint path')
    parser.add_argument('--paths_list_files', type=str,
                        default='train_test_files/Lv3Train_towers_80x80_augm6')
    
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')
    parser.add_argument('--plot', action='store_true', help='Set this flag to generate histogram plot of errors')

    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG,
                        datefmt='%Y-%m-%d %H:%M:%S')
    
    start_time = time.time()
    
    DEVICE = args.device
    logging.info(f'DEVICE: {DEVICE}')
    logging.info(f"VOTES: {VOTES}")

    # Read data files
    path_list_files = args.paths_list_files
    path_list_files_abs = resolve_project_path(path_list_files, PROJECT_ROOT)

    if not os.path.isdir(path_list_files_abs):
        raise FileNotFoundError(
            f"Directory not found: {path_list_files_abs}. "
            f"Original argument: {path_list_files}. cwd: {os.getcwd()}"
        )
    test_files_path = os.path.join(path_list_files_abs, 'test_all_files.txt')
    if not os.path.isfile(test_files_path):
        # older splits only have test_files.txt (pc windows reduced to 40%)
        logging.warning(f'{test_files_path} not found, using test_files.txt instead')
        test_files_path = os.path.join(path_list_files_abs, 'test_files.txt')
    logging.info(f'Test files: {test_files_path}')

    with open(test_files_path, 'r') as f:
        test_files = f.read().splitlines()

    DATASET = str(args.n_points)+'_V'+str(VOTES) + 'testNoEdif'
    logging.info(f'DATASET: {DATASET}')

    # load model
    model_checkpoint_abs = resolve_project_path(args.model_checkpoint, PROJECT_ROOT)
    model, MODEL_NAME = load_model(model_checkpoint_abs, N_CLASSES, n_feat=N_FEATURES_TOWERS, device=DEVICE, return_name=True)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    output_dir_abs = args.output_dir

    # store in csv file
    with open(os.path.join(output_dir_abs, 'IoU-results-prod-ixID-%s_%s.csv' % (MODEL_NAME, DATASET)), 'a') as fid: #w+
        writer = csv.writer(fid)
        # Write the header for the CSV file
        writer.writerow(["Tile", "Ground IoU", "Tower IoU", "Lines IoU", "Wind Turbine IoU", "Surrounding IoU", "Mean IoU"])
    
        in_path = '/dades/LIDAR/towers_detection/TRAIN_*'

        # list of tiles
        tiles = list(set([path_f.split('_')[-2].split('.')[0] for path_f in test_files]))
        logging.info(f"Number of tiles: {len(tiles)}")
        tiles.sort()

        experiment = f'{MODEL_NAME}_{DATASET}'
        print(f"Model name: {experiment}")
        print(f"Tiles: {tiles}")
        n_pts_tower=[]

        # Global accumulators for dataset-level metrics (confusion matrix, overall IoU)
        targets_global = np.empty(0, dtype=int)
        preds_global = np.empty(0, dtype=int)

        for i, tile in enumerate(tiles):
            print(f'--------- TILE: {tile} ({i+1}/{len(tiles)}) --------- ')  

            test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

            # Get predictions and targets for the tile
            targets_arr, preds_arr, n_data, n_pts_tower = test(args.output_dir,
                                                               args.n_workers,
                                                               model,
                                                               test_files,
                                                               args.n_points,
                                                               n_pts_tower=n_pts_tower)
            if len(n_data)== 0:
                continue
            # Append this tile's predictions to global accumulators
            if targets_arr.size:
                targets_global = np.concatenate([targets_global, targets_arr])
                preds_global = np.concatenate([preds_global, preds_arr])

            # Debug: log per-tile class distribution to help diagnose NaNs and sparse classes
            try:
                unique_t, counts_t = np.unique(targets_arr, return_counts=True)
                unique_p, counts_p = np.unique(preds_arr, return_counts=True)
                logging.info(f"Tile {tile} targets count: {dict(zip(unique_t.tolist(), counts_t.tolist()))}")
                logging.info(f"Tile {tile} preds   count: {dict(zip(unique_p.tolist(), counts_p.tolist()))}")
                
            except Exception as e:
                logging.warning(f"Could not compute per-tile distribution for {tile}: {e}")
            
            # compute IoUs
            iou = {
                'ground': get_iou_np(targets_arr, preds_arr, 0),
                'tower': get_iou_np(targets_arr, preds_arr, 1),
                'lines': get_iou_np(targets_arr, preds_arr, 2),
                'wind_turbine': get_iou_np(targets_arr, preds_arr, 3),
                'surr': get_iou_np(targets_arr, preds_arr, 4),
            }

            # Compute the mean IoU for the relevant classes (ignoring NaNs)
            iou_arr = [iou['tower'], iou['surr'], iou['wind_turbine'], iou['lines']]  # Can adjust classes included
            mean_iou = np.nanmean(iou_arr)
            logging.info(f"Tile {tile} IoUs: {iou}, Mean IoU: {mean_iou}")

            # Write the IoU results for this tile into the CSV
            writer.writerow([tile, iou['ground'], iou['tower'], iou['lines'], iou['wind_turbine'], iou['surr'], mean_iou])

        # confusion matrix computed on the whole dataset (all tiles)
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
            with open(os.path.join(args.output_dir, 'confusion_matrix_' + experiment + '.txt'), 'w') as filehandle:
                json.dump(cm.tolist(), filehandle)

            # ----- Calculate Precision, Recall, and F-score per class from confusion matrix -----------
            csv_metrics_path = os.path.join(args.output_dir, f'Fscore_metrics_{experiment}.csv')
            with open(csv_metrics_path, 'w', newline='') as metrics_file:
                metrics_writer = csv.writer(metrics_file)
                metrics_writer.writerow(['Class_ID', 'Precision', 'Recall', 'F1_Score'])

                non_ground_precisions = []
                non_ground_recalls = []
                non_ground_f1s = []

                for i in range(N_CLASSES):
                    tp = cm[i, i]
                    fp = cm[:, i].sum() - tp
                    fn = cm[i, :].sum() - tp
                    
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                    
                    metrics_writer.writerow([i, precision, recall, f1])
                    logging.info(f"Class {i} -> Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

                    # Accumulate metrics for all classes except Ground (assuming Ground is index 0)
                    if i > 0:
                        non_ground_precisions.append(precision)
                        non_ground_recalls.append(recall)
                        non_ground_f1s.append(f1)

                # Calculate and append the average row
                if non_ground_precisions:
                    avg_precision = sum(non_ground_precisions) / len(non_ground_precisions)
                    avg_recall = sum(non_ground_recalls) / len(non_ground_recalls)
                    avg_f1 = sum(non_ground_f1s) / len(non_ground_f1s)
                    
                    metrics_writer.writerow([]) # Empty row for readability
                    metrics_writer.writerow(['Average (w/o Ground)', avg_precision, avg_recall, avg_f1])
                    logging.info(f"Average (w/o Ground) -> Precision: {avg_precision:.4f}, Recall: {avg_recall:.4f}, F1: {avg_f1:.4f}")
            # ------------------------------------------------------------------------------------------

            global_prec, global_rec = precision_recall_for_class(targets_global, preds_global, 1)
            global_prec = global_prec * 100 if not np.isnan(global_prec) else global_prec
            global_rec = global_rec * 100 if not np.isnan(global_rec) else global_rec
            logging.info(f"Global towers precision: {global_prec}, recall: {global_rec}")
        else:
            logging.warning('No predictions collected; confusion matrix not written.')

        time_min = round((time.time() - start_time) / 60, 3)
        logging.info("--- TOTAL TIME: %s min ---" % str(time_min))

        # At the end of the script, plot a histogram of points predicted as "tower" with no towers in targets
        plot_tower_histogram(n_pts_tower, args.output_dir, plot=args.plot)