import argparse
import os.path
import time
import torch
import sys
import logging

sys.path.append('/home/m.caros/work/3DSemanticSegmentation')
from src.datasets import CAT3SamplingDataset
from src.models.pointnet2_sem_seg import PointNet2
from utils.utils import *
from utils.utils_plot import *
from utils.get_metrics import *
from prettytable import PrettyTable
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


def load_model(model_checkpoint, n_classes):
    checkpoint = torch.load(model_checkpoint)

    # model
    model = PointNet2(num_classes=n_classes).to(DEVICE)
    model = model.apply(weights_init)
    model = model.apply(inplace_relu)

    model.load_state_dict(checkpoint['model'])
    weights = checkpoint['weights']
    batch_size = checkpoint['batch_size']
    learning_rate = checkpoint['lr']
    number_of_points = checkpoint['number_of_points']
    epochs = checkpoint['epoch']
    logging.info('---------- Checkpoint loaded ----------')

    model_name = model_checkpoint.split('/')[-1].split('.')[0].split(':')[0]
    logging.info(f'Model name: {model_name} ')
    logging.info(f"Weights: {weights.cpu().numpy()}")
    logging.info(f"Batch size: {batch_size}")
    logging.info(f"Learning rate: {learning_rate}")
    logging.info(f"Number of points: {number_of_points}")
    logging.info(f'Model trained for {epochs} epochs')

    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name_param, parameter in model.named_parameters():
        # if not parameter.requires_grad: continue
        # parameter.requires_grad = False # Freeze all layers
        params = parameter.numel()
        table.add_row([name_param, params])
        total_params += params
    # print(table)
    logging.info(f"Total Trainable Params: {total_params}")

    return model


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
                                       use_z=True,
                                       keep_labels=True,
                                       is_prod=True,
                                       check_files=False,
                                       tile_ids=True,
                                       remove_classes=[6, 76, 77, 135, 12], #TODO ADD CLASSES TO REMOVE
                                       max_id = MAX_ID)
    # Datalaoders
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=1,
                                                  shuffle=False,
                                                  num_workers=number_of_workers,
                                                  drop_last=False)

    preds_tile = torch.zeros((MAX_ID, N_CLASSES), dtype=torch.int64)
    labels_tile = np.zeros((MAX_ID, N_CLASSES), dtype=np.int64)

    with torch.no_grad():
        for i, data in enumerate(progressbar(test_dataloader, )):

            pointcloud, targets, file_name, ids, n_o_points = data  # [batch, n_samp, n_sampled_p, dims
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

                # # debug and plot
                # if plot_objects and (1 in set(targets.numpy()) or 3 in set(targets.numpy())):
                #     preds_all = preds.cpu().numpy()
                    
                #     if 1 in set(preds_all):
                #         obj_class=1
                #     else:
                #         obj_class=2
                #     pc_np=pc.cpu().numpy()
                #     plot_two_pointclouds_z(pc_np,
                #                             pc_np,
                #                             labels=pc_np[:,-1],
                #                             labels_2=preds_all,
                #                             name=file_name ,
                #                             path_plot=os.path.join(output_dir, 'plots/preds'),
                #                             point_size=2,
                #                             target_class=obj_class,
                #                             label_names=['Ground', 'Tower', 'Power lines', 'Surrounding', 'Wind turbine'])

                if knn_smpl:
                    break

                elif v == 0:
                    # add labels to labels_tile
                    # ix_labels = torch.tensor([id_to_index_map[id_val] for id_val in ids_ini.numpy()], dtype=torch.int64)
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

            n_o_points_int = int(n_o_points.item()) if isinstance(n_o_points, torch.Tensor) else int(n_o_points)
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

            # If IoU for either class is below 50, plot the point cloud
            # if  plot_errors and (num_predicted_tower > 20 or 0 < iou_tower < 0.5): 
            #     pc_np = pc.cpu().numpy()
            #     preds_all = preds
            #     plot_two_pointclouds_z(pc_np[:n_o_points],
            #                            pc_np[:n_o_points],
            #                            labels=pc_np[:, -1][:n_o_points],
            #                            labels_2=preds_all[:n_o_points],
            #                            name=f"{file_name}_iouTower{round(iou_tower)}_iouLine{round(iou_lines)}",
            #                            path_plot=os.path.join(output_dir, 'plots/errors'),
            #                            point_size=2,
            #                            target_class=1,  # Adjust target class if needed
            #                            label_names=['Ground', 'Tower', 'Power lines', 'Surrounding', 'Wind turbine'])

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
                        default='/home/m.caros/work/3DSemanticSegmentation/src/results/test_metrics',
                        help='output directory')
    parser.add_argument('--n_workers', type=int, default=4, help='number of workers for the dataloader')
    parser.add_argument('--n_points', type=int, default=8000, help='number of points per point cloud')
    parser.add_argument('--model_checkpoint', type=str,
                        # default='src/checkpoints/seg_03-24noRoof_30.pth',
                        # default='src/checkpoints/seg_03-27all_noRoof_213.pth',
                        default='src/checkpoints/prod/seg_03-05_z_48.pth',
                        help='models checkpoint path')
    parser.add_argument('--in_path', type=str,
                        default=
                        ['/dades/LIDAR/towers_detection/B23_80x80_s40_p8k_id_f32']
                        )
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')

    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                        level=logging.DEBUG,
                        datefmt='%Y-%m-%d %H:%M:%S')
    
    DEVICE = args.device
    logging.info(f'DEVICE: {DEVICE}')
    logging.info(f"VOTES: {VOTES}")

    # load model
    model = load_model(args.model_checkpoint, N_CLASSES)
    MODEL_NAME = args.model_checkpoint.split('/')[-1].split(':')[0]

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # store in csv file
    with open(os.path.join(args.output_dir, 'IoU-results-prod-ixID-%s.csv' % MODEL_NAME), 'a') as fid: #w+
        writer = csv.writer(fid)
        # Write the header for the CSV file
        writer.writerow(["Tile", "Ground IoU", "Tower IoU", "Lines IoU", "Surrounding IoU", "Wind Turbine IoU", "Mean IoU"])
    
        for in_path in args.in_path:
            test_files = glob.glob(in_path + '/*.pt')

            start_time = time.time()
            DATASET = in_path.split('/')[-1]
            logging.info(f'DATASET: {DATASET}')

            # list of tiles
            tiles = list(set([path_f.split('_')[-2].split('.')[0] for path_f in test_files]))
            logging.info(f"Number of tiles: {len(tiles)}")
            tiles.sort()

            # Initialize empty arrays here if IoU needs to be computed for the whole dataset. Result is more rigorous
            # preds_arr = np.empty(0, dtype=int)
            # targets_arr = np.empty(0, dtype=int)

            dataset = f'knn_{VOTES}V_' + str(N_SAMPLES) + 's_8k' + MODEL_NAME + '_' + DATASET
            print(f"Dataset config: {dataset}")
            print(tiles)

            n_pts_tower=[]

            for tile in tiles:
                print(f'--------- TILE: {tile} --------- ')  # Example: tile='300546' 282553

                test_files = glob.glob(os.path.join(in_path, '*' + tile + '*.pt'))

                # Initialize empty arrays to avoid filling RAM, IoU computed for each tile.
                # preds_arr = np.empty(0, dtype=int)
                # targets_arr = np.empty(0, dtype=int)

                # Get predictions and targets for the tile
                targets_arr, preds_arr, n_data, n_pts_tower, _ = test(args.output_dir,
                                                                    args.n_workers,
                                                                    model,
                                                                    test_files,
                                                                    args.n_points,
                                                                    plot_objects=False,
                                                                    plot_errors=False,
                                                                    n_pts_tower=n_pts_tower
                                                                    )
                
                if len(n_data)== 0:
                    continue
            
                # compute IoUs
                iou = {
                    'ground': get_iou_np(targets_arr, preds_arr, 0),
                    'tower': get_iou_np(targets_arr, preds_arr, 1),
                    'lines': get_iou_np(targets_arr, preds_arr, 2),
                    'surr': get_iou_np(targets_arr, preds_arr, 3),
                    'wind_turbine': get_iou_np(targets_arr, preds_arr, 4),
                }

                # Compute the mean IoU for the relevant classes (ignoring NaNs)
                iou_arr = [iou['tower'], iou['surr'], iou['wind_turbine'], iou['lines']]  # Can adjust classes included
                mean_iou = np.nanmean(iou_arr)
                # Write the IoU results for this tile into the CSV
                writer.writerow([tile, iou['ground'], iou['tower'], iou['lines'], iou['surr'], iou['wind_turbine'], mean_iou])

        # At the end of the script, plot a histogram of points predicted as "tower" with no towers in targets
        # if n_pts_tower:
        #     # Save n_pts_tower to a CSV file
        #     with open(os.path.join(args.output_dir, 'n_pts_tower_no_targets_editats.csv'), 'w', newline='') as csvfile:
        #         csv_writer = csv.writer(csvfile)
        #         # csv_writer.writerow(["Number of Points Predicted as Tower with No Towers in Targets"])
        #         csv_writer.writerows([[n] for n in n_pts_tower])

        #     plt.figure(figsize=(10, 6))
        #     plt.hist(n_pts_tower, bins=200, color='blue', alpha=0.7, log=True)
        #     plt.xlim(0, 400)
        #     plt.title('Histogram of Points Predicted as Tower with No Towers in Targets')
        #     plt.xlabel('Number of Points Predicted as Tower')
        #     plt.ylabel('Frequency')
        #     plt.grid(True)
        #     plt.savefig(os.path.join(args.output_dir, 'predicted_tower_no_target_histogram.png'))
        #     plt.close()

        # # confusion matrix
        # cm = confusion_matrix(targets_arr, preds_arr)
        # print(f'confusion matrix: \n{cm}\n')
        # with open(os.path.join(args.output_dir, 'confusion_matrix_' + dataset + '.txt'), 'w') as filehandle:
        #     json.dump(cm.tolist(), filehandle)

        time_min = round((time.time() - start_time) / 60, 3)
        print("--- TOTAL TIME: %s min ---" % str(time_min))
