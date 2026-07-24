import argparse
import json
import os.path
import time
import torch
import logging
import sys
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from utils.utils import *
from utils.utils_plot import *
from utils.get_metrics import *
import torch.nn.functional as F
from src.config import *
from sklearn.metrics import confusion_matrix
import csv
from src.datasets import vehiclesSamplingDataset
from src.models.pointnet2_sem_seg import *

torch.multiprocessing.set_sharing_strategy('file_system')

global DATASET, DEVICE


def custom_collate_fn(batch):
    """Custom collate function to handle type inconsistencies in the dataset."""
    pointcloud = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch]).long()
    file_names = [item[2] for item in batch]
    ids = torch.stack([torch.tensor(item[3], dtype=torch.int64) if not isinstance(item[3], torch.Tensor) 
                       else item[3].long() for item in batch])
    extra = torch.stack([item[4] for item in batch]) if len(batch[0]) > 4 and batch[0][4] is not None else None
    
    return pointcloud, targets, file_names, ids, extra


def test(output_dir,
         number_of_workers,
         model,
         batch_size,
         list_files,
         n_points,
         plot_objects=False,
         plot_errors=False,
         n_pts_obj=None):
    """
    Test segmentation with classes:
    0: Terreny (Ground)
    1: Vehicles
    2: Edificis_damunt (Buildings above)
    3: Façanes (Facades)
    4: Altres (Others)
    """
    
    # net to eval mode
    model = model.eval()

    # Initialize dataset
    test_dataset = vehiclesSamplingDataset(task='segmentation',
                                            n_points=n_points,
                                            files=list_files,
                                            fixed_num_points=True,
                                            return_coord=False,
                                            remove_classes=[135.], # ADD CLASSES TO REMOVE
                                            max_id = MAX_ID,
                                            hag_log_alpha=HAG_LOG_ALPHA,)
    # Datalaoders
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=batch_size,
                                                  shuffle=False,
                                                  num_workers=number_of_workers,
                                                  drop_last=False,
                                                  collate_fn=custom_collate_fn)
    point_ids_all = []
    targets_all = []
    preds_all = []

    if n_pts_obj is None:
        n_pts_obj = []

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_dataloader, )):

            pointcloud, targets, file_name, ids, _ = data  # [batch, 4096, 8], [batch, 4096], [batch], [batch, 4096]
            point_ids = ids.cpu().to(torch.int64).view(-1).numpy()
            targets_flat = targets.view(-1).cpu().numpy()

            file_name = file_name[0].split('/')[-1].split('.')[0]  # pc_B23_ETehpt421601_w212
            # tile = file_name.split('_')[-2]

            pc = pointcloud.to(DEVICE) 
            pc = pc.transpose(2, 1) # [batch, 4096, 8] -> [batch, 8, 4096]

            # get logits from model
            preds, _ = model(pc)  # [batch, n_points,  n_class]

            # get predictions
            class_dim = 2
            preds = F.softmax(preds, dim=class_dim).argmax(dim=class_dim)  # [batch, n_points]

            # ----------------- postprocessing functions -----------------------------------
            preds = apply_ground_postprocess(preds, pc, feature_index=5)  # feature_index=5 corresponds to is_ground in the input features

            preds = rm_small_vehicle_preds(preds, min_vehicle_points=MIN_PTS_TOWER)
            # Remove vehicle predictions that are above a certain height threshold when it is not a bridge
            preds = rm_vehicles_above_threshold(preds, pc, threshold=5., max_hag=50.)  # Adjust threshold as needed based on validation results
            # ------------------------------------------------------------------------------

            point_ids_all.append(point_ids)
            targets_all.append(targets_flat)
            preds_cpu = preds.cpu()
            preds_all.append(preds_cpu.view(-1).numpy())

            # plot if there are any predicted vehicles in the first point cloud of the batch
            # Check for vehicle class (1) explicitly rather than summing label values
            if plot_objects and (preds_cpu[0] == 1).any().item():
                # Use first cloud predictions directly (we only plot the first cloud)
                preds_plot = preds_cpu[0]

                xyz = torch.concat([pointcloud[:, :, :2], pointcloud[:, :, 7:8]], dim=2)
                xyz = xyz[0,:,:] 

                plot_pc_tensorboard(xyz,
                                    labels_left=targets[0].cpu(),
                                    tag=file_name + '_preds', 
                                    step=0,
                                    classes=N_CLASSES, 
                                    class_names=['0) Terreny', '1) Vehicles', '2) Edificis_damunt', '3) Façanes', '4) Altres'],
                                    model_name= MODEL_NAME,
                                    directory=os.path.join(output_dir, 'plots'),
                                    labels_right=preds_plot,
                                    title_left='Targets', 
                                    title_right='Predictions',
                                    is_train=False)

        # ---------------------------------- end inference loop ------------------------------------------------------

        point_ids_all = np.concatenate(point_ids_all)
        targets_all = np.concatenate(targets_all)
        preds_all = np.concatenate(preds_all, axis=0)

        # Multiple overlapping sub-tiles can contain the same original point id.
        # We collapse them here so each unique point is counted once in metrics.
        point_ids, inverse = np.unique(point_ids_all, return_inverse=True)
        # The first occurrence provides the reference target label for that point id.
        first_occurrence = np.unique(point_ids_all, return_index=True)[1]
        targets = targets_all[first_occurrence]

        # Count votes per point id and class, then pick the most frequent class.
        pred_votes = np.zeros((len(point_ids), N_CLASSES), dtype=np.int64)
        np.add.at(pred_votes, (inverse, preds_all), 1)
        preds = pred_votes.argmax(axis=1)

        torch.cuda.empty_cache()

    return targets, preds, point_ids, n_pts_obj



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='src/results/test_metrics/vehicles',help='output directory')
    parser.add_argument('--n_workers', type=int, default=4, help='number of workers for the dataloader')
    parser.add_argument('--n_points', type=int, default=4096, help='number of points per point cloud')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size for testing')
    parser.add_argument('--model_checkpoint', type=str, help='models checkpoint path',
                        # default='src/checkpoints/0526-1134feat4.pth')
                        # default='src/checkpoints/0526-1126feat7.pth')
                        # default='src/checkpoints/0601-1220bridge.pth')
                        # default='src/checkpoints/0607-0940znorm_bestVal_loss_e200.pth')
                        # default='src/checkpoints/0607-0940znorm_e230.pth')
                        # default='src/checkpoints/vehicles/0702-1439all_e277.pth')
                        # default='src/checkpoints/vehicles/0702-1425znorm_e272.pth')
                        default='src/checkpoints/vehicles/best/0702-1439all.pth')
    parser.add_argument('--paths_list_files', type=str,
                        # default='train_test_files/terlidar_vehicles_25x25_urbanBuffer30m_augm2') # uncomment for torregrossa
                        default='train_test_files/vehicles_editats_25x25s5_urbanBuffer30m_espolla') # uncomment for espolla
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')
    parser.add_argument('--plot', action='store_true', help='Whether to plot objects in TensorBoard')

    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG,
                        datefmt='%Y-%m-%d %H:%M:%S')
    
    start_time = time.time()
    
    DEVICE = args.device
    logging.info(f'DEVICE: {DEVICE}')

    # Read data files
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
        # /dades/LIDAR/vehicle_detection/TERLIDAR-VEHICLES_filtratUrbaBuffer30m/pc_TER-VEHICLES_438656_ICGC_w3737.pt
    
    DATASET = str(args.n_points) + '5m'
    logging.info(f'DATASET: {DATASET}')

    # load model
    model_checkpoint_abs = resolve_project_path(args.model_checkpoint, PROJECT_ROOT)
    model, MODEL_NAME = load_model(model_checkpoint_abs, N_CLASSES, n_feat=N_FEATURES, device=DEVICE, return_name=True)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    output_dir_abs = args.output_dir
    # store in csv file 'a' for appending results of different datasets, w+ to create if not exists
    with open(os.path.join(output_dir_abs, 'metrics-vehicles-%s_%s.csv' % (MODEL_NAME, DATASET)), 'a') as fid: #w+
        writer = csv.writer(fid)
        # Write the header for the CSV file
        writer.writerow(["Tile", "Terreny IoU", "Vehicles IoU", "Edificis_damunt IoU", "Façanes IoU", "Altres IoU", "Mean IoU",
                 "Vehicles Precision", "Vehicles Recall"])
    
        # Get the directory path from the first file
        in_path = os.path.dirname(test_files[0])  # Get the directory path from

        # in_path = test_files[0].split('pc_')[0]  # Get the directory path from the first file

        # list of tiles
        tiles = list(set([path_f.split('_')[-3].split('.')[0] for path_f in test_files]))
        logging.info(f"Number of tiles: {len(tiles)}")
        tiles.sort()

        dataset = f'{MODEL_NAME}_{DATASET}'
        print(f"Model name: {dataset}")
        print(f"Tiles: {tiles}")
        n_pts_vehicle=[]

        # Global accumulators for dataset-level metrics (confusion matrix, overall IoU)
        targets_global = np.empty(0, dtype=int)
        preds_global = np.empty(0, dtype=int)

        for tile in tiles:
            print(f'--------- TILE: {tile} --------- ')  

            test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

            # Get predictions and targets for the tile
            targets_arr, preds_arr, n_data, n_pts_vehicle = test(args.output_dir,
                                                                args.n_workers,
                                                                model,
                                                                args.batch_size,
                                                                test_files,
                                                                args.n_points,
                                                                plot_objects=args.plot,
                                                                n_pts_obj=n_pts_vehicle
                                                                )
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

            # compute IoUs for all classes (per tile results already written to CSV)
            iou = {
                'terreny': get_iou_np(targets_arr, preds_arr, 0),
                'vehicles': get_iou_np(targets_arr, preds_arr, 1),
                'edificis_damunt': get_iou_np(targets_arr, preds_arr, 2),
                'facades': get_iou_np(targets_arr, preds_arr, 3),
                'altres': get_iou_np(targets_arr, preds_arr, 4),
            }

            # Compute the mean IoU for all classes (ignoring NaNs)
            iou_arr = [iou['vehicles'], iou['edificis_damunt'], iou['facades'], iou['altres']]  # Can adjust classes included
            mean_iou = np.nanmean(iou_arr)
            logging.info(f"Tile {tile} IoUs: {iou}, Mean IoU: {mean_iou}")

            veh_precision, veh_recall = precision_recall_for_class(targets_arr, preds_arr, 1)
            veh_precision = veh_precision * 100 if not np.isnan(veh_precision) else veh_precision
            veh_recall = veh_recall * 100 if not np.isnan(veh_recall) else veh_recall
            logging.info(f"Tile {tile} Vehicles precision: {veh_precision}, recall: {veh_recall}")

            # Write the IoU results for this tile into the CSV
            writer.writerow([tile, iou['terreny'], iou['vehicles'], iou['edificis_damunt'], iou['facades'], iou['altres'], mean_iou,
                             veh_precision, veh_recall])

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
            with open(os.path.join(args.output_dir, 'confusion_matrix_' + dataset + '.txt'), 'w') as filehandle:
                json.dump(cm.tolist(), filehandle)

            global_prec, global_rec = precision_recall_for_class(targets_global, preds_global, 1)
            global_prec = global_prec * 100 if not np.isnan(global_prec) else global_prec
            global_rec = global_rec * 100 if not np.isnan(global_rec) else global_rec
            logging.info(f"Global vehicles precision: {global_prec}, recall: {global_rec}")
        else:
            logging.warning('No predictions collected; confusion matrix not written.')

        time_min = round((time.time() - start_time) / 60, 3)
        print("--- TOTAL TIME: %s min ---" % str(time_min))
