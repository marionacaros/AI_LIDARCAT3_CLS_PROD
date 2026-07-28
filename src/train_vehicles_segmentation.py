import argparse
import torch
import torch.optim as optim
import time
# from torch.utils.tensorboard import SummaryWriter
import logging
import datetime
# from prettytable import PrettyTable
import random
import os
import sys
import wandb
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

torch.multiprocessing.set_sharing_strategy('file_system')

from src.datasets import vehiclesDataset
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
        n_sampled,
        batch_size,
        epochs,
        learning_rate,
        number_of_workers,
        model_checkpoint,
        device='cuda'):
    
    start_time = time.time()

    logging.info(f"Device: {device}")

    # Tensorboard location and model name
    now = datetime.datetime.now()
    # location = 'src/runs/vehicles/'
    NAME = now.strftime("%m%d-%H%M")
    writer_train = None
    writer_val = None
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
        project="lidarcat3-vehicles",
        name=NAME,
        config={
            # Training hyperparameters
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "number_of_points": n_sampled,
            "number_of_workers": number_of_workers,
            "device": device,
            "paths_list_files": path_list_files_abs,
            "model_checkpoint": model_checkpoint,
            # Config parameters
            "n_classes": N_CLASSES,
            "n_features": N_FEATURES,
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
    val_files_path = os.path.join(path_list_files_abs, 'val_files.txt')
    test_files_path = os.path.join(path_list_files_abs, 'test_files.txt')

    with open(train_files_path, 'r') as f:
        train_files = f.read().splitlines()

    with open(val_files_path, 'r') as f:
        val_files = f.read().splitlines()

    with open(test_files_path, 'r') as f:
        test_files = f.read().splitlines()

    print(f'len train files: {len(train_files)}')
    print(f'len val files: {len(val_files)}')
    print(f'len test files: {len(test_files)}')

    # train with all available data
    # train_files = train_files + val_files + test_files # combine train and val files for training

    train_files = train_files + val_files 
    print(f'len train files: {len(train_files)}')

    # Initialize datasets
    train_dataset = vehiclesDataset(
                                task='segmentation',
                                number_of_points=n_sampled,
                                files=train_files,
                                fixed_num_points=True,
                                use_z=True,
                                remove_classes=[135.],
                                hag_log_alpha=HAG_LOG_ALPHA
                                )
    val_dataset = vehiclesDataset(
                                task='segmentation',
                                number_of_points=n_sampled,
                                files=test_files,
                                fixed_num_points=True,
                                use_z=True,
                                remove_classes=[135.],
                                hag_log_alpha=HAG_LOG_ALPHA
                                )


    logging.info(f'Samples for training: {len(train_dataset)}')
    logging.info(f'Samples for validation: {len(val_dataset)}')
    logging.info(f'Task: {train_dataset.task}')

    # Datalaoders
    train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=batch_size,
                                                   shuffle=True,
                                                   num_workers=number_of_workers,
                                                   drop_last=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                 batch_size=batch_size,
                                                 shuffle=True,
                                                 num_workers=number_of_workers,
                                                 drop_last=True)
    # models
    pointnet = PointNet2(num_classes=N_CLASSES, num_feat=N_FEATURES)
    pointnet.to(device)
    pointnet = pointnet.apply(weights_init)
    pointnet = pointnet.apply(inplace_relu)

    # optimizer
    # optimizer = optim.AdamW(pointnet.parameters(), lr=learning_rate, betas=(0.9, 0.999),
                            # eps=1e-08, weight_decay=1e-4)
    optimizer = optim.Adam(pointnet.parameters(), lr=learning_rate, betas=(0.9, 0.999),
                           eps=1e-08,weight_decay=1e-4)
    # classes
    # 0  Terreny
    # 1  Vehicles
    # 2  Edificis_damunt
    # 3  Façanes
    # 4  Altres

    # loss
    c_weights = torch.tensor([0.5, 2, 1, 1, 1]).float().to(device)
    ignore_class = -1
    ls = 0.0
    loss_f = torch.nn.CrossEntropyLoss(weight=c_weights, reduction='mean', ignore_index=ignore_class, label_smoothing=ls)
    # loss_f = FocalLoss(gamma=2.0, weight=c_weights, ignore_index=ignore_class, reduction='mean')

    wandb.config.update({
        "loss_weights": c_weights.cpu().tolist(),
        "loss_function": "CrossEntropyLoss",
        "label_smoothing": ls,
        "ignore_index": ignore_class,
    })


    if model_checkpoint:
        print('Loading checkpoint')
        checkpoint = torch.load(model_checkpoint)
        pointnet.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        optimizer.param_groups[0]['lr'] = learning_rate

        logging.info('---------- Checkpoint loaded ----------')
        model_name = model_checkpoint.split('/')[-1].split('.')[0].split(':')[0]
        logging.info(f'Model name: {model_name} ')
        logging.info(f"Weights: {checkpoint['weights'].cpu().numpy()}")
        logging.info(f"Batch size: { checkpoint['batch_size']}")
        logging.info(f"Learning rate: {checkpoint['lr']}")
        logging.info(f"Number of points: {checkpoint['number_of_points']}")

    # schedulers
    scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs-10)  

    best_vloss = 1_000_000.
    best_iou_vehicle = 0.
    epochs_since_improvement = 0

    for epoch in tqdm(range(epochs)):
        epoch_train_loss = []
        epoch_train_acc = []
        epoch_val_loss = []
        epoch_val_acc = []
        iou = {
            'Terreny_train': [],
            'Terreny_val': [],
            'Vehicles_train': [],
            'Vehicles_val': [],
            'Edificis_damunt_train': [],
            'Edificis_damunt_val': [],
            'Façanes_train': [],
            'Façanes_val': [],
            'Altres_train': [],
            'Altres_val': [],
            'mean_iou_train': [],
            'mean_iou_val': [],
        }

        # --------------------------------------------- train loop ---------------------------------------------
        for data in train_dataloader:
            metrics, targets, preds = train_loop(data, optimizer, loss_f, pointnet, writer_train,
                                                 True, epoch, device=device, model_name=NAME)
            targets = targets.view(-1)
            preds = preds.view(-1)
            
            # compute metrics
            metrics = get_accuracy(preds, targets, metrics)

            # Segmentation labels:
            iou['Terreny_train'].append(get_iou_obj(targets, preds, 0))
            iou['Vehicles_train'].append(get_iou_obj(targets, preds, 1))
            iou['Edificis_damunt_train'].append(get_iou_obj(targets, preds, 2))
            iou['Façanes_train'].append(get_iou_obj(targets, preds, 3))
            iou['Altres_train'].append(get_iou_obj(targets, preds, 4))

            # tensorboard
            epoch_train_loss.append(metrics['loss'].cpu().item())
            epoch_train_acc.append(metrics['accuracy'])

        scheduler_cosine.step()
        # --------------------------------------------- val loop ---------------------------------------------

        with torch.no_grad():

            for data in val_dataloader:
                metrics, targets, preds = train_loop(data, optimizer, loss_f, pointnet, writer_val,
                                                     False, 1, device=device, model_name=NAME)
                targets = targets.view(-1)
                preds = preds.view(-1)
                metrics = get_accuracy(preds, targets, metrics)

                iou['Terreny_val'].append(get_iou_obj(targets, preds, 0))
                iou['Vehicles_val'].append(get_iou_obj(targets, preds, 1))
                iou['Edificis_damunt_val'].append(get_iou_obj(targets, preds, 2))
                iou['Façanes_val'].append(get_iou_obj(targets, preds, 3))
                iou['Altres_val'].append(get_iou_obj(targets, preds, 4))

                # tensorboard
                epoch_val_loss.append(metrics['loss'].cpu().item())  # in val ce_loss and total_loss are the same
                epoch_val_acc.append(metrics['accuracy'])

        # ------------------------------------------------------------------------------------------------------
        # Save checkpoint
        if np.mean(epoch_val_loss) < best_vloss:
            name = NAME
            save_checkpoint(name, epoch, epochs_since_improvement, pointnet, optimizer, metrics['accuracy'],
                            batch_size, learning_rate, n_sampled, weights=c_weights, 
                            color_dropout=COLOR_DROPOUT, checkpoint_dir='src/checkpoints/all_vehicles')
            print(f'model {name} saved at epoch {epoch}')
            epochs_since_improvement = 0
            best_vloss = np.mean(epoch_val_loss)
        else:
            epochs_since_improvement += 1
        if epochs_since_improvement > 200:
            exit()
        
        # save checkpoint when val IoU vehicle is larger
        if epoch > 150 and iou['Vehicles_val'][-1] > best_iou_vehicle:
            name = NAME + '_bestIouVal'
            save_checkpoint(name, epoch, epochs_since_improvement, pointnet, optimizer, metrics['accuracy'],
                            batch_size, learning_rate, n_sampled, weights=c_weights, 
                            color_dropout=COLOR_DROPOUT, checkpoint_dir='src/checkpoints/all_vehicles')
            best_iou_vehicle = iou['Vehicles_val'][-1]
            print(f'model {name} saved at epoch {epoch} with val IoU vehicle: {best_iou_vehicle:.4f}')

        # Tensorboard
        # writer_train.add_scalar('loss', np.nanmean(epoch_train_loss), epoch)
        # writer_val.add_scalar('loss', np.nanmean(epoch_val_loss), epoch)
        # writer_train.add_scalar('accuracy', np.nanmean(epoch_train_acc), epoch)
        # writer_val.add_scalar('accuracy', np.nanmean(epoch_val_acc), epoch)
        # writer_val.add_scalar('epochs_since_improvement', epochs_since_improvement, epoch)
        # writer_val.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
        # writer_train.add_scalar('_iou_Terreny', np.nanmean(iou['Terreny_train']), epoch)
        # writer_val.add_scalar('_iou_Terreny', np.nanmean(iou['Terreny_val']), epoch)
        # writer_train.add_scalar('_iou_Vehicles', np.nanmean(iou['Vehicles_train']), epoch)
        # writer_val.add_scalar('_iou_Vehicles', np.nanmean(iou['Vehicles_val']), epoch)
        # writer_train.add_scalar('_iou_Edificis_damunt', np.nanmean(iou['Edificis_damunt_train']), epoch)
        # writer_val.add_scalar('_iou_Edificis_damunt', np.nanmean(iou['Edificis_damunt_val']), epoch)
        # writer_train.add_scalar('_iou_Façanes', np.nanmean(iou['Façanes_train']), epoch)
        # writer_val.add_scalar('_iou_Façanes', np.nanmean(iou['Façanes_val']), epoch)
        # writer_train.add_scalar('_iou_Altres', np.nanmean(iou['Altres_train']), epoch)
        # writer_val.add_scalar('_iou_Altres', np.nanmean(iou['Altres_val']), epoch)
        # writer_train.flush()
        # writer_val.flush()

        # Weights & Biases logging
        wandb.log({
            "epoch": epoch,
            "train/loss": np.nanmean(epoch_train_loss),
            "val/loss": np.nanmean(epoch_val_loss),
            "train/accuracy": np.nanmean(epoch_train_acc),
            "val/accuracy": np.nanmean(epoch_val_acc),
            "learning_rate": optimizer.param_groups[0]['lr'],
            "epochs_since_improvement": epochs_since_improvement,
            "train/iou_Terreny": np.nanmean(iou['Terreny_train']),
            "val/iou_Terreny": np.nanmean(iou['Terreny_val']),
            "train/iou_Vehicles": np.nanmean(iou['Vehicles_train']),
            "val/iou_Vehicles": np.nanmean(iou['Vehicles_val']),
            "train/iou_Edificis_damunt": np.nanmean(iou['Edificis_damunt_train']),
            "val/iou_Edificis_damunt": np.nanmean(iou['Edificis_damunt_val']),
            "train/iou_Façanes": np.nanmean(iou['Façanes_train']),
            "val/iou_Façanes": np.nanmean(iou['Façanes_val']),
            "train/iou_Altres": np.nanmean(iou['Altres_train']),
            "val/iou_Altres": np.nanmean(iou['Altres_val']),
        })

    print("--- TOTAL TIME: %s h ---" % (round((time.time() - start_time) / 3600, 3)))
    
    # Finish wandb run
    wandb.finish()


def train_loop(data, optimizer, ce_loss, pointnet, w_tensorboard=None, train=True,
               epoch=0, device='cuda', model_name=None):
    """
    :return:
    metrics, targets, preds, last_epoch
    """
    metrics = {'accuracy': []}
    pc, targets, filenames = data
    pc = pc.float()
    fname_0 = filenames[0].split('/')[-1].split('.')[0]

    random_indices = torch.randperm(4096)
    pc = pc.index_select(1, random_indices)         # [batch_size, 4096, dims]
    targets = targets.index_select(1, random_indices)  # [batch_size, 4096]

    # point cloud rotation (applies to xyz channels in feature dim)
    pc[:, :, :3] = rotate_point_cloud_z(pc[:, :, :3])

    # Move to device and transpose to match PointNet expected input
    pc, targets = pc.to(device), targets.to(device)
    pc = pc.transpose(2, 1)  # [batch_size, dims, n_sampled]

    # color dropout -> zero out G, B, NDVI channels across the feature dimension
    if train:
        if random.random() < COLOR_DROPOUT:
            # pc[:, 5:8, :] = 0  #  G, B, NDVI channels
            pc[:, 4:5, :] = 0  #  NDVI 

    # Pytorch accumulates gradients. We need to clear them out before each instance
    optimizer.zero_grad()
    if train:
        pointnet = pointnet.train()
    else:
        pointnet = pointnet.eval()

    # PointNet model
    # logits: [batch_size, N_CLASSES, n_sampled]
    logits, _ = pointnet(pc)
    # reshape for loss: [batch_size * n_sampled, N_CLASSES]
    logits = logits.contiguous().view(-1, N_CLASSES)
    # targets flattened: [batch_size * n_sampled]
    batch_size = pc.shape[0]
    n_sampled = pc.shape[2]
    targets = targets.contiguous().view(-1)

    # get predictions (argmax on logits is equivalent for predicted class and faster)
    preds = logits.detach().argmax(dim=1).to(torch.long)

    metrics['loss'] =  ce_loss(logits, targets) #+ aux_loss
    
    # plot predictions 
    if epoch % 25 == 0 and epoch > 150 and random.random() < 0.1:
        targets_plot = targets.view(batch_size, n_sampled)[0].cpu()
        preds_plot = preds.view(batch_size, n_sampled)[0].cpu()

        # targets and predictions in one side-by-side figure.
        plot_pc_tensorboard(pc[0, :, :].T.cpu(), 
                            labels_left=targets_plot, 
                            tag=fname_0 + '_preds', 
                            step=epoch,
                            classes=N_CLASSES, 
                            model_name=model_name,
                            directory='src/runs/figures',
                            labels_right=preds_plot,
                            title_left='Targets', 
                            title_right='Predictions')

    if train:
        metrics['loss'].backward()
        optimizer.step()

    # is_ground postprocess
    preds = apply_ground_postprocess(preds, pc, feature_index=5)

    return metrics, targets, preds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths_list_files', type=str,
                        # default='train_test_files/terlidar_vehicles_25x25_urbanBuffer30m_augm2')  
                        default='train_test_files/vehicles_editats_25x25s5_urbanBuffer30m_espolla')
    parser.add_argument('--n_points', type=int, default=4096, help='number of points per cloud')
    parser.add_argument('--batch_size', type=int, default=80, help='batch size')
    parser.add_argument('--epochs', type=int, default=300, help='number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--n_workers', type=int, default=4, help='number of workers for the dataloader')
    parser.add_argument('--checkpoint', type=str, help='models checkpoint path')
                        # default='src/checkpoints/best_vehicles/0607-0940znorm_e230.pth')
    parser.add_argument('--device', type=str, default='cuda', help='device to be used, cuda or cpu')

    args = parser.parse_args()
    # sys.path.append('/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/')

    train(
        args.paths_list_files,
        args.n_points,
        args.batch_size,
        args.epochs,
        args.lr,
        args.n_workers,
        args.checkpoint,
        args.device)
