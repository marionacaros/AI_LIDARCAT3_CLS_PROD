import torch
import argparse
import torch.optim as optim
import time
# from torch.utils.tensorboard import SummaryWriter
import logging
import datetime
import random
import sys
import wandb
import os
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

torch.multiprocessing.set_sharing_strategy('file_system')

from src.datasets import CAT3Dataset
from src.models.pointnet2_sem_seg import *
from src.config import *
from utils.utils import *
from utils.get_metrics import *
from utils.utils_plot import plot_pc_tensorboard

random.seed(4)
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                    level=logging.INFO,
                    datefmt='%Y-%m-%d %H:%M:%S')


def train(
        path_list_files,
        n_points,
        batch_size,
        epochs,
        learning_rate,
        number_of_workers,
        model_checkpoint,
        device='cuda'):
    
    start_time = time.time()

    # Tensorboard location and plot names
    now = datetime.datetime.now()
    # location = 'src/runs/prod/'
    NAME = now.strftime("%m%d-%H%M") + '_towNoEdif' 

    # Tensorboard
    # writer_train = SummaryWriter(location + NAME + '_train')
    # writer_val = SummaryWriter(location + NAME + '_val')
    # logging.info(f"Tensorboard runs: {writer_train.get_logdir()}")

    # Resolve split list path from project root so execution does not depend on cwd.
    if os.path.isabs(path_list_files):
        path_list_files_abs = path_list_files
    else:
        path_list_files_abs = os.path.abspath(os.path.join(PROJECT_ROOT, path_list_files))

    if not os.path.isdir(path_list_files_abs):
        raise FileNotFoundError(
            f"Split directory not found: {path_list_files_abs}. "
            f"Original argument: {path_list_files}. cwd: {os.getcwd()}"
        )

    # Initialize Weights & Biases
    wandb.init(
        project="lidarcat3-towers",
        name=NAME,
        config={
            # Training hyperparameters
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "number_of_points": n_points,
            "number_of_workers": number_of_workers,
            "device": device,
            "paths_list_files": path_list_files_abs,
            "model_checkpoint": model_checkpoint,
            # Config parameters
            "n_classes": N_CLASSES,
            "n_features": N_FEATURES_TOWERS,
            "color_dropout": COLOR_DROPOUT,
            "weighing_method": WEIGHING_METHOD,
            # Optimizer settings
            "optimizer": "Adam",
            "optimizer_betas": (0.9, 0.999),
            "optimizer_eps": 1e-8,
            "optimizer_weight_decay": 1e-4,
            # Scheduler
            "scheduler": "CosineAnnealingLR",
            "scheduler_T_max": epochs - 10,
            "hag_log_alpha": HAG_LOG_ALPHA,
        }
    )

    # Data
    train_files_path = os.path.join(path_list_files_abs, 'train_files.txt')
    val_files_path = os.path.join(path_list_files_abs, 'test_files.txt')

    with open(train_files_path, 'r') as f:
        train_files = f.read().splitlines()

    with open(val_files_path, 'r') as f:
        val_files = f.read().splitlines()

    random.shuffle(train_files)
    random.shuffle(val_files)

    # Initialize datasets
    train_dataset = CAT3Dataset(
                                task='segmentation',
                                number_of_points=n_points,
                                files=train_files, 
                                fixed_num_points=True,
                                is_train=True,
                                # remove_classes=[6, 76, 77, 135, 12], # taulat, façanes, soroll, solapament
                                sample_below2m=False,
                                color_dropout=COLOR_DROPOUT,
                                check_files=False,
                                # filtered_paths_filename='train_test_files/filtered_train_files.txt'
                                )
    val_dataset = CAT3Dataset(
                                task='segmentation',
                                number_of_points=n_points,
                                files=val_files,
                                fixed_num_points=True,
                                is_train=True,
                                # remove_classes=[6, 76, 77, 135, 12],
                                sample_below2m=False,
                                color_dropout=0.0,
                                check_files=False,
                                # filtered_paths_filename='train_test_files/filtered_val_files.txt'
                                )

    logging.info(f"--------------------------------------------------")
    logging.info(f'MODEL NAME: {NAME}')
    logging.info(f"--------------------------------------------------")
    logging.info(f'Samples for training: {len(train_dataset)}')
    logging.info(f'Samples for validation: {len(val_dataset)}')
    logging.info(f'Task: {train_dataset.task}')

    # Datalaoders
    train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=batch_size,
                                                   shuffle=True,
                                                   num_workers=number_of_workers,
                                                   drop_last=True,
                                                   pin_memory=True,     # ADDED
                                                   prefetch_factor=2)
    val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                 batch_size=batch_size,
                                                 shuffle=False,
                                                 num_workers=number_of_workers,
                                                 drop_last=True,
                                                 pin_memory=True)
    # models
    pointnet = PointNet2(num_classes=N_CLASSES, num_feat=N_FEATURES_TOWERS)
    pointnet.to(device)

    pointnet = pointnet.apply(weights_init)
    pointnet = pointnet.apply(inplace_relu)

    # optimizer AdamW
    # optimizer = optim.AdamW(pointnet.parameters(), lr=learning_rate, betas=(0.9, 0.999),
    #                         eps=1e-08, weight_decay=1e-4)
    optimizer = optim.Adam(pointnet.parameters(), lr=learning_rate, betas=(0.9, 0.999),
                           eps=1e-08,
                           weight_decay=1e-4)

    c_weights = [0.5, 3, 3, 1, 1]  # ground, towers, lines, wind turbine, surrounding
    logging.info(f'Weights: {c_weights}\n')

    c_weights = torch.tensor(c_weights).float().to(device)

    # loss
    ls = 0.0
    ce_loss = torch.nn.CrossEntropyLoss(weight=c_weights, reduction='mean', ignore_index=-1, label_smoothing=ls)

    wandb.config.update({
        "loss_weights": c_weights.cpu().tolist(),
        "loss_function": "CrossEntropyLoss",
        "label_smoothing": ls,
    })


    if model_checkpoint:
        checkpoint = torch.load(model_checkpoint)
        pointnet.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        optimizer.param_groups[0]['lr'] = learning_rate

        logging.info('************ Checkpoint loaded *******************')
        model_name = model_checkpoint.split('/')[-1].split('.')[0].split(':')[0]
        logging.info(f'Model name: {model_name} ')
        logging.info(f"Weights: {checkpoint['weights'].cpu().numpy()}")
        logging.info(f"Batch size: { checkpoint['batch_size']}")
        logging.info(f"Learning rate: {checkpoint['lr']}")
        logging.info(f"Number of points: {checkpoint['number_of_points']}")
        logging.info('**************************************************')


    scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs-10)  

    best_vloss = 1_000_000.
    epochs_since_improvement = 0
    best_iou_tower = 0.0

    for epoch in tqdm(range(epochs)):
        epoch_train_loss = []
        epoch_val_loss = []
        iou = {
            'tower_train': [],
            'tower_val': [],
            'building_train': [],
            'building_val': [],
            'ground_train': [],
            'ground_val': [],
            'wires_train': [],
            'wires_val': [],
            'turbine_train': [],
            'turbine_val': [],
            'surr_train': [],
            'surr_val': [],
            'mean_iou_train': [],
            'mean_iou_val': [],
        }

        # --------------------------------------------- train loop ---------------------------------------------
        for data in train_dataloader:
            metrics, targets, preds = train_loop(data, optimizer, ce_loss, pointnet, None,
                                                 True, epoch, device=device, model_name=NAME)
            targets = targets.view(-1)
            preds = preds.view(-1)

            # compute metrics
            # metrics = get_accuracy(preds, targets, metrics)
            # 0 -> ground (classes 2, 8, 75 )
            # 1 -> towers (classe 15)
            # 2 -> lines (classe 14)
            # 3 -> wind turbine (classe 68) 
            # 4 -> surrounding

            # Segmentation labels:
            iou['ground_train'].append(get_iou_obj(targets, preds, 0))
            iou['tower_train'].append(get_iou_obj(targets, preds, 1))
            iou['wires_train'].append(get_iou_obj(targets, preds, 2))
            iou['turbine_train'].append(get_iou_obj(targets, preds, 3))
            iou['surr_train'].append(get_iou_obj(targets, preds, 4))

            train_loss = metrics['loss'].cpu().item()

            # wandb.log({"train/batch_loss": train_loss,"epoch": epoch})
            # wandb.log({"train/batch_iou_tower": iou['tower_train'][-1],"epoch": epoch})

            # logging.info(f"Epoch {epoch} - Train loss: {train_loss:.4f} - Train IoU tower: {iou['tower_train'][-1]:.4f} - Train IoU lines: {iou['wires_train'][-1]:.4f}")
            epoch_train_loss.append(train_loss)
            # writer_train.add_scalar('loss_iter', np.nanmean(epoch_train_loss[-1]), epoch * len(train_dataloader) + len(epoch_train_loss))

        scheduler_cosine.step()

        # Determine if we should run validation this epoch
        # run_val = (epoch % 5 == 0) or (epoch > 50)
        run_val = True

        # --------------------------------------------- val loop ---------------------------------------------
        if run_val:
            with torch.no_grad():

                for data in val_dataloader:
                    metrics, targets, preds = train_loop(data, optimizer, ce_loss, pointnet, None,
                                                        False, 1, device=device, model_name=NAME)
                    targets = targets.view(-1)
                    preds = preds.view(-1)

                    iou['ground_val'].append(get_iou_obj(targets, preds, 0))
                    iou['tower_val'].append(get_iou_obj(targets, preds, 1))
                    iou['wires_val'].append(get_iou_obj(targets, preds, 2))
                    iou['turbine_val'].append(get_iou_obj(targets, preds, 3))
                    iou['surr_val'].append(get_iou_obj(targets, preds, 4))

                    val_loss = metrics['loss'].cpu().item()  # in val ce_loss and total_loss are the same

                    epoch_val_loss.append(val_loss)

                    # writer_val.add_scalar('loss_iter', np.nanmean(epoch_val_loss[-1]), epoch * len(val_dataloader) + len(epoch_val_loss))

        # ------------------------------------------------------------------------------------------------------
        # Save checkpoint
        mean_epoch_val_loss = np.mean(epoch_val_loss)
        if mean_epoch_val_loss < best_vloss:
            name = NAME
            save_checkpoint(name, epoch, epochs_since_improvement, pointnet, optimizer, None,
                            batch_size, learning_rate, n_points, weights=c_weights, 
                            color_dropout=COLOR_DROPOUT)
            logging.info(f"Model saved at epoch {epoch} - Val loss: {mean_epoch_val_loss:.4f} - Val IoU tower: {np.mean(iou['tower_val']):.4f}")

            epochs_since_improvement = 0
            best_vloss = mean_epoch_val_loss

        else:
            epochs_since_improvement += 1

            if epoch > 10:

                name = NAME + '_e' + str(epoch) + '_iou' + str(np.mean(iou['tower_val'])*100)[:4]
                save_checkpoint(name, epoch, epochs_since_improvement, pointnet, optimizer, None,
                                batch_size, learning_rate, n_points, weights=c_weights, 
                                color_dropout=COLOR_DROPOUT)
                logging.info(f"Model saved at epoch {epoch} - Val loss: {mean_epoch_val_loss:.4f} - Val IoU tower: {np.mean(iou['tower_val']):.4f}")

        # Tensorboard
        # writer_train.add_scalar('loss', np.nanmean(epoch_train_loss), epoch)
        # writer_val.add_scalar('loss', np.nanmean(epoch_val_loss), epoch)
        # writer_val.add_scalar('epochs_since_improvement', epochs_since_improvement, epoch)
        # writer_val.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
        # writer_train.add_scalar('_iou_ground', np.nanmean(iou['ground_train']), epoch)
        # writer_train.add_scalar('_iou_tower', np.nanmean(iou['tower_train']), epoch)
        # writer_train.add_scalar('_iou_surr', np.nanmean(iou['surr_train']), epoch)
        # writer_train.add_scalar('_iou_wires', np.nanmean(iou['wires_train']), epoch)
        # writer_train.add_scalar('_iou_wind_turbine', np.nanmean(iou['turbine_train']), epoch)
        # writer_train.flush()
        
        # if run_val:
        #     writer_val.add_scalar('_iou_tower', np.nanmean(iou['tower_val']), epoch)
        #     writer_val.add_scalar('_iou_ground', np.nanmean(iou['ground_val']), epoch)
        #     writer_val.add_scalar('_iou_surr', np.nanmean(iou['surr_val']), epoch)
        #     writer_val.add_scalar('_iou_wires', np.nanmean(iou['wires_val']), epoch)
        #     writer_val.add_scalar('_iou_wind_turbine', np.nanmean(iou['turbine_val']), epoch)
        # writer_val.flush()

        # Weights & Biases logging
        wandb.log({
            "epoch": epoch,
            "train/loss": np.nanmean(epoch_train_loss),
            "val/loss": np.nanmean(epoch_val_loss),
            "learning_rate": optimizer.param_groups[0]['lr'],
            "epochs_since_improvement": epochs_since_improvement,
            "train/iou_Terreny": np.nanmean(iou['ground_train']),
            "val/iou_Terreny": np.nanmean(iou['ground_val']),
            "train/iou_Torres": np.nanmean(iou['tower_train']),
            "val/iou_Torres": np.nanmean(iou['tower_val']),
            "train/iou_Molins": np.nanmean(iou['turbine_train']),
            "val/iou_Molins": np.nanmean(iou['turbine_val']),
            "train/iou_Linies": np.nanmean(iou['wires_train']),
            "val/iou_Linies": np.nanmean(iou['wires_val']),
            "train/iou_Altres": np.nanmean(iou['surr_train']),
            "val/iou_Altres": np.nanmean(iou['surr_val']),
        })

    logging.info("--- TOTAL TIME: %s h ---" % (round((time.time() - start_time) / 3600, 3)))
    wandb.finish()

def train_loop(data, optimizer, ce_loss, pointnet, w_tensorboard=None, train=True,
               epoch=0, device='cuda', model_name=None):
    """
    :return:
    metrics, targets, preds, last_epoch
    """
    metrics = {'accuracy': []}
    pc, targets, filenames = data
    pc = pc.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    # Pytorch accumulates gradients. We need to clear them out before each instance
    optimizer.zero_grad()
    if train:
        pointnet = pointnet.train()
    else:
        pointnet = pointnet.eval()

    logits, _ = pointnet(pc) # pc shape [batch, 7, 4096]
    logits = logits.contiguous().view(-1, N_CLASSES) # [points, n-classes]
    targets = targets.contiguous().view(-1)

    # CrossEntropy loss
    metrics['loss'] = ce_loss(logits, targets)

    # get predictions
    preds = logits.detach().argmax(dim=1).to(torch.long)

    # plot predictions of val dataset
    if not train and random.random() < 0.1 and torch.any(targets[:4096] == 1):
    # if epoch % 5 == 0 and epoch > 0 and random.random() < 0.1 and torch.any(targets[:4096] == 1):
        fname_0 = filenames[0].split('/')[-1].split('.')[0]
        preds_plot = preds[:4096].detach().cpu()
        targets_plot = targets[:4096].detach().cpu()
        
        plot_pc_tensorboard(pc[0, :, :].T.detach().cpu(),
                            labels_left=targets_plot, 
                            tag=fname_0, 
                            step=epoch,
                            classes=N_CLASSES, 
                            model_name=model_name,
                            directory='src/runs/figures',
                            labels_right=preds_plot,
                            title_left='Targets', 
                            title_right='Predictions',
                            writer_tensorboard=None)

    if train:
        metrics['loss'].backward()
        optimizer.step()

    return metrics, targets, preds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths_list_files', type=str,
                        default='train_test_files/NoEdif_train_towers_80x80_augm6')  
    parser.add_argument('--number_of_points', type=int, default=4096, help='number of points per cloud')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--epochs', type=int, default=300, help='number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
<<<<<<< HEAD
    parser.add_argument('--n_workers', type=int, default=8, help='number of workers for the dataloader')
    parser.add_argument('--model_checkpoint', type=str,
                        # default='src/checkpoints/0630-1401_tow_e136.pth')
    )
=======
    parser.add_argument('--n_workers', type=int, default=4, help='number of workers for the dataloader')
    parser.add_argument('--model_checkpoint', type=str,
                        # default='src/checkpoints/0630-1401_tow_e136.pth'
                        )
>>>>>>> e8ab9a8a9b1fdc101b9d870402dcb96b74501c21
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')

    args = parser.parse_args()

    logging.info('------------- Arguments --------------------------')
    for arg_name, arg_value in vars(args).items():
        logging.info(f'  {arg_name}: {arg_value}')   
    
    logging.info('--------------------------------------------------')


    train(
        args.paths_list_files,
        args.number_of_points,
        args.batch_size,
        args.epochs,
        args.learning_rate,
        args.n_workers,
        args.model_checkpoint,
        args.device)
