from utils.utils import *
import torch.utils.data as data
import torch
import numpy as np
import math
import logging
from utils.utils_plot import *
import os
import csv
import time
import logging

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s',
                    level=logging.INFO,
                    datefmt='%Y-%m-%d %H:%M:%S')


############################################# TRAIN DATASETS  ###############################################


class vehiclesDataset(data.Dataset):

    def __init__(self,
                 task='segmentation',
                 number_of_points=None,
                 files=None,
                 fixed_num_points=True,
                 return_xyz=False,
                 use_z=True,
                 add_noise_to_pc=False,
                 remove_classes=[],
                 hag_log_alpha = None
                 ):

        self.task = task
        self.n_points = number_of_points
        self.files = files
        self.return_xyz = return_xyz
        self.fixed_num_points = fixed_num_points
        self.classes_mapping = {}
        self.paths_files = self.files
        self.use_z = use_z
        self.add_noise_to_pc=add_noise_to_pc
        self.remove_classes = remove_classes
        self.hag_log_alpha = hag_log_alpha
        self.min_ground_points = 300
        self.hag_clip = 10.0    # choose 3-10m to emphasize small objects

        
    def __len__(self):
        return len(self.paths_files)

    def _raise_if_empty(self, pc, point_file):
        if pc.shape[0] == 0:
            raise ValueError(f"EMPTY POINT CLOUD AFTER FILTERS: {point_file}")

    def __getitem__(self, index):
        """
        :param index: index of the file
            input dims: x, y, z, class, I, R, G, NIR, NDVI, HAG, point_ID, point_ID
        :return: pc: [n_points, 5], labels, filename
            out dims: x, y, log(HAG), I, NDVI, is_ground, is_bridge, z 
        """
        try:
            filename = self.paths_files[index]
            pc, _, _ = self.prepare_data(filename)

            default_class = 4 # classe Altres

            # get labels depending on task
            labels = self.get_labels_segmen(pc, default_class=default_class)

            if self.use_z: # out dims: x, y, log(HAG), I, NDVI, is_ground, is_bridge, z [4096, 8]
                pc = torch.cat((pc[:, :2], pc[:, 10:11],  pc[:, 4:6], pc[:, 8:10], pc[:, 2:3]), dim=1)
            else:
                # feat 4  out dims: x, y, log(HAG), I, NDVI, is_ground, is_bridge
                pc = torch.cat((pc[:, :2], pc[:, 10:11],  pc[:, 4:5], pc[:, 5:6], pc[:, 8:9]), dim=1)

            self._raise_if_empty(pc, filename)
            return pc, labels, filename
        except Exception as error:
            print(f"ERROR LLEGINT TILE {self.paths_files[index]}: {error}".upper(), flush=True)
            return self.__getitem__((index + 1) % len(self.paths_files))


    def prepare_data(self,
                     point_file,
                     train=True,
                     return_xyz=False):
        """
        Out dimensions of point cloud :
        0 - x normalized between -1 and 1
        1 - y normalized between -1 and 1
        2 - z normalized between 0 and 1
        3 - label
        4 - I
        5 - NDVI normalized between -1 and 1 -> [0,1]
        6 - HAG (already normalized by max HAG)
        7 - point ID
        8 - is_ground
        9 - is_bridge
        10 - log(HAG)

        :param point_file: path of file
        Args:
            point_file (str): Path to a saved point cloud `.pt` file.
            train (bool): If True, function returns only the processed point
                cloud; if False it additionally returns `(pc, xyz, ids)`.

        Returns:
            If `train` is True: torch.Tensor of shape [num_points, dims].
            If `train` is False: tuple `(pc, xyz, ids)` where
                `pc` is the processed tensor, `xyz` contains original coordinates
                (if requested), `ids` are original point IDs.
        """
        sample_pts = self.n_points
        xyz_raw = torch.Tensor()
        ids_raw = torch.Tensor()

        with open(point_file, 'rb') as f:
            pc = torch.load(f)

        if not train:
            xyz_raw = pc[:, :3].clone()
            ids_raw = pc[:, 7].clone()

        pc = pc.to(torch.float32) # float32 es carrega les coordenades
        
        # Get number of unique points in subtile
        # n_unique_points = pc.shape[0]

        # Filter classes
        mask = ~torch.isin(pc[:, 3], torch.tensor(self.remove_classes, device=pc.device))
        pc = pc[mask]
        if not train:
            xyz_raw = xyz_raw[mask]
            ids_raw = ids_raw[mask]
        self._raise_if_empty(pc, point_file)

        # normalize axes between -1 and 1
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        
        # local z normalization
        pc[:, 2] = (pc[:, 2] - pc[:, 2].min()) / (pc[:, 2].max() - pc[:, 2].min())

        ground_mask = (pc[:, 3] == 2) | (pc[:, 3] == 8) | (pc[:, 3] == 75) | (pc[:, 3] == 17) # BRIDGES ADDED
        bridge_mask = (pc[:, 3] == 17) # BRIDGES ADDED

        # add ground as feature
        is_ground = (ground_mask).unsqueeze(1).float()
        # add bridge as feature
        is_bridge = (bridge_mask).unsqueeze(1).float()
        pc = torch.cat((pc, is_ground, is_bridge), dim=1)

        # make sure intensity and color are in range (0,1)
        pc[:, 4] = torch.clamp(pc[:, 4], 0.0, 1.0)  
        pc[:, 5] = torch.clamp(pc[:, 5], 0.0, 1.0)  # ADDED

        hag = pc[:,6] 

        # hag_norm_clip = (np.clip(hag, 0.0, self.hag_clip) / self.hag_clip).unsqueeze(1).float() # 3-10m to emphasize small objects
        # pc = torch.cat((pc, hag_norm_clip), dim=1)

        # log scale HAG
        hag = torch.clamp(hag, 0.0, 1.0)
        alpha = float(self.hag_log_alpha) if self.hag_log_alpha is not None else 20.0
        denom = math.log1p(alpha)
        log_hag = torch.log1p(alpha * hag) / denom
        pc = torch.cat((pc, log_hag.unsqueeze(1).float()), dim=1)

        if train:
            # Remove small cars 
            mask = (pc[:, 3] == 64)  
            if 0 < mask.sum() < 10:  
                pc = pc[~mask]  # Remove these points from the point cloud
                ground_mask = ground_mask[~mask]
                self._raise_if_empty(pc, point_file)

        # SAMPLING STRATEGY:
        if self.fixed_num_points and pc.shape[0] > sample_pts:
            # Keep at most 400 ground points (LAS classes 2, 8, 75).
            ground_indices = torch.where(ground_mask)[0]
            if ground_indices.numel() > self.min_ground_points:
                n_excess = pc.shape[0] - sample_pts
                n_ground_to_remove = min(ground_indices.numel() - self.min_ground_points, n_excess)
                remove_ground_indices = ground_indices[torch.randperm(ground_indices.numel())[:n_ground_to_remove]]
                keep_mask = torch.ones(pc.shape[0], dtype=torch.bool, device=pc.device)
                keep_mask[remove_ground_indices] = False
                pc = pc[keep_mask]
                if not train:
                    xyz_raw = xyz_raw[keep_mask]
                    ids_raw = ids_raw[keep_mask]

            # If there are still too many points, remove from classes buildings (6, 77) and facades (76) first.
            if not train and pc.shape[0] > sample_pts:
                n_excess = pc.shape[0] - sample_pts
                building_facade_mask = (pc[:, 3] == 6) | (pc[:, 3] == 77) | (pc[:, 3] == 76)
                building_facade_indices = torch.where(building_facade_mask)[0]
                if building_facade_indices.numel() > 0:
                    n_to_remove = min(building_facade_indices.numel(), n_excess)
                    remove_indices = building_facade_indices[torch.randperm(building_facade_indices.numel())[:n_to_remove]]
                    keep_mask = torch.ones(pc.shape[0], dtype=torch.bool, device=pc.device)
                    keep_mask[remove_indices] = False
                    pc = pc[keep_mask]
                    #udpate xyz_raw and ids_raw accordingly
                    xyz_raw = xyz_raw[keep_mask]
                    ids_raw = ids_raw[keep_mask]

            # If there are still too many points, remove from top to bottom (highest z first).
            if pc.shape[0] > sample_pts:

                n_excess = pc.shape[0] - sample_pts
                # Exponential sampling on z: high points are more likely to be removed
                h_min = 0.06 # 3/50
                # recompute hag from the (possibly filtered) pc so indices match
                hag = pc[:, 6]
                h_max = hag.max()
                denom = (h_max - h_min).clamp(min=1e-6)
                alpha_exp = 20.0

                # candidate indices = points above threshold (>= 3m)
                cand_idx = torch.nonzero(hag >= h_min).squeeze(1)
                
                if cand_idx.numel() >= n_excess:
                    hag_norm_c = torch.clamp((hag[cand_idx] - h_min) / denom, 0.0, 1.0)
                    weights = torch.exp(alpha_exp * hag_norm_c)
                    # guard and normalize
                    weights = torch.where(torch.isfinite(weights), weights, torch.full_like(weights, 1e-6))
                    probs = weights / (weights.sum() + 1e-12)
                    local_remove = torch.multinomial(probs, n_excess, replacement=False)
                    remove_top_indices = cand_idx[local_remove]
                else:
                    # not enough high points — fall back to weighted sampling over all points
                    hag_norm = torch.clamp((hag - h_min) / denom, 0.0, 1.0)
                    weights = torch.exp(alpha_exp * hag_norm)
                    weights = torch.where(torch.isfinite(weights), weights, torch.full_like(weights, 1e-6))
                    probs = weights / (weights.sum() + 1e-12)
                    remove_top_indices = torch.multinomial(probs, n_excess, replacement=False)
                    # DEBUG
                    # if (pc[:, 3] == 64).sum() > 0 and (remove_top_indices.unsqueeze(1) == torch.where(pc[:, 3] == 64)[0].unsqueeze(0)).any():
                        # print(f"{point_file}")
                
                keep_mask = torch.ones(pc.shape[0], dtype=torch.bool, device=pc.device)
                keep_mask[remove_top_indices] = False
                pc = pc[keep_mask]
                if not train:
                    xyz_raw = xyz_raw[keep_mask]
                    ids_raw = ids_raw[keep_mask]

        # duplicate points if needed
        if self.fixed_num_points and pc.shape[0] < sample_pts:
            points_needed = sample_pts - pc.shape[0]
            rdm_list = torch.randint(0, pc.shape[0], (points_needed,))
            extra_points = pc[rdm_list, :]
            pc = torch.cat([pc, extra_points], dim=0)
            if not train:
                xyz_raw = torch.cat([xyz_raw, xyz_raw[rdm_list]], dim=0)
                ids_raw = torch.cat([ids_raw, ids_raw[rdm_list]], dim=0).long()

        return pc, xyz_raw, ids_raw #, n_unique_points


    def get_labels_segmen(self, pointcloud, default_class=4):
        """
        Get labels for segmentation

        Segmentation labels with ground:
        0  Terreny (classes 2, 8, 75 i ponts(17))
        1  Vehicles
        2  Edificis i punts per sobre
        3  Façanes
        4  Altres (vegetacio i altres punts del terreny aquí)


        :param pointcloud: [num_points, dim]
        :return labels: classes of points [num_points]
        """
        segment_labels = pointcloud[:, 3]
        
        # Initialize result with default class
        result = torch.full_like(segment_labels, default_class, dtype=torch.long)
        
        result[(segment_labels == 2) | (segment_labels == 8) | (segment_labels == 75) | (segment_labels == 17)] = 0      # Terreny
        result[segment_labels == 64] = 1                               # Vehicles
        result[(segment_labels == 6) | (segment_labels == 77)] = 2     # Edificis
        result[segment_labels == 76] = 3                               # Façanes
        
        return result


############################################# TEST & INFERENCE DATASETS  ###############################################


class vehiclesSamplingDataset(vehiclesDataset):

    def __init__(self,
                 task='segmentation',
                 n_points=None,
                 files=None,
                 fixed_num_points=True,
                 return_coord=False,
                 remove_classes=[],
                 max_id=100_000_000,
                 hag_log_alpha = None,
                 use_z= True
                 ):

        super().__init__(task, n_points, files, fixed_num_points)
        self.n_points = n_points
        self.return_xyz = return_coord
        self.paths_files = files
        self.remove_classes = remove_classes
        self.max_id = max_id
        self.hag_log_alpha = hag_log_alpha
        self.use_z = use_z

            
    def __len__(self):
        return len(self.paths_files)
    

    def __getitem__(self, index):
        """
        :param 
        index: index of the file

        :return: 
        pc: [n_points, dims]  out dims: x, y, log(HAG), I, NDVI, is_ground, is_bridge, z 
        labels: [n_points]
        filename: str
        ids: [n_points]
        xyz: [n_points, 3]
           
        """
        try:
            filename = self.paths_files[index]
            pc, xyz, ids = self.prepare_data(filename, train=False, return_xyz=self.return_xyz)

            default_class = 4

            # get labels depending on num classes and dataset
            labels = self.get_labels_segmen(pc, default_class=default_class)  # [n_points]

            # out dims: x, y, log(HAG), I, NDVI, is_ground, is_bridge, z [4096, 8]
            pc = torch.cat((pc[:, :2], pc[:, 10:11],  pc[:, 4:6], pc[:, 8:10], pc[:, 2:3]), dim=1)

            # Forçar tipus de dades pel batch
            pc = pc.to(torch.float32)
            labels = labels.to(torch.long)
            ids = ids.to(torch.long)
            xyz = xyz.to(torch.float32)

            return pc, labels, filename, ids, xyz
        
        except Exception as error:
            print(f"ERROR LLEGINT TILE {self.paths_files[index]}: {error}".upper(), flush=True)
            return self.__getitem__((index + 1) % len(self.paths_files))




class CAT3Dataset(data.Dataset):

    def __init__(self,
                 task='segmentation',
                 number_of_points=None,
                 files=None,
                 fixed_num_points=True,
                 return_xyz=False,
                 use_windturbine=True,
                 is_train=True,
                 add_noise_to_pc=False,
                 remove_classes=[],
                 color_dropout=0.0,
                 sample_below2m=False,
                 default_class = 4,
                 check_files = False,
                 filtered_paths_filename=None,
                 hag_max_m=200.0

                 ):

        self.task = task
        self.n_points = number_of_points
        self.files = files
        self.return_xyz = return_xyz
        self.fixed_num_points = fixed_num_points
        self.classes_mapping = {}
        self.paths_files = self.files
        self.use_windturbine = use_windturbine
        self.is_train = is_train
        self.add_noise_to_pc=add_noise_to_pc
        self.remove_classes = remove_classes
        self.color_dropout = color_dropout
        self.transform = PointCloudTransform(is_train=self.is_train, color_dropout=self.color_dropout)
        self.default_class = default_class  # classe Altres
        self.hag_max_m = float(hag_max_m)


        # if check_files:

        #     print(f'Num files before height filtering = {len(self.paths_files)}')

        #     filtered_files = []
        #     if filtered_paths_filename:
        #         files_path = os.path.dirname(filtered_paths_filename)
        #         if files_path:
        #             os.makedirs(files_path, exist_ok=True)

        #         # Open the file only when persistence is requested.
        #         with open(filtered_paths_filename, 'a', newline='') as fid:
        #             writer = csv.writer(fid)

        #             for file in self.paths_files:
        #                 # Filter condition
        #                 if not self.check_file(file):
        #                     filtered_files.append(file)
        #                     writer.writerow([file])
        #     else:
        #         for file in self.paths_files:
        #             # Filter condition
        #             if not self.check_file(file):
        #                 filtered_files.append(file)

        #     # 3. Update your class variable and print the final count
        #     self.paths_files = filtered_files
        #     print(f'Num files after height filtering = {len(self.paths_files)}')

    
    def _safe_load_pc(self, point_file, max_retries=6, sleep_time=10):
        """
        Safely loads a point cloud file, retrying if the host goes down 
        (e.g., catching OSError when a mounted drive disconnects).
        """
        for attempt in range(max_retries):
            try:
                with open(point_file, 'rb') as f:
                    return torch.load(f)
            except OSError as e:
                logging.warning(f"Attempt {attempt + 1}/{max_retries}: Could not open {point_file}. Error: {e}. Sleeping for {sleep_time}s...")
                time.sleep(sleep_time)
        
        logging.error(f"Failed to load {point_file} after {max_retries} retries. Host is definitively down.")
        raise OSError(f"Host is down: Cannot access {point_file}")


    def __len__(self):
        return len(self.paths_files)

    def __getitem__(self, index):
        """
        :param index: index of the file
        :return: pc: [n_points, 6], labels, filename
            out dims: x, y, HAG, I, NDVI, z [n_points, 6]
           
        """
        try:
            filename = self.paths_files[index]
            pc = self.prepare_data(filename)
            labels = self.get_labels_segmen(pc)  # [n_points]

            # out dims: x, y, HAG, I, NDVI, z [4096, 6]
            pc = torch.cat((pc[:, :2], pc[:, 6:7],  pc[:, 4:6], pc[:, 2:3]), dim=1)

            # Apply rotation transform
            pc = self.transform(pc)

            # Guarantee labels are Long tensors for CrossEntropyLoss
            labels = labels.to(torch.long)

            return pc, labels, filename
        except Exception as error:
            print(f"ERROR LLEGINT TILE {self.paths_files[index]}: {error}".upper(), flush=True)
            return self.__getitem__((index + 1) % len(self.paths_files))

    def check_file(self, point_file):
        """
        return: remove: boolean is True if max hag in point cloud < 5 meters or not enough points
        """
        remove = False

        # with open(point_file, 'rb') as f:
        #     pc = torch.load(f) # [points, 8]

        # Safely load the point cloud
        pc = self._safe_load_pc(point_file) # [points, 8]

        pc = pc[~torch.isin(pc[:, 3], torch.tensor(self.remove_classes))]

        if pc.shape[0] < self.n_points:
            remove = True
            return remove
        
        # Check if max HAG is short so no objects can be there.
        # HAG was normalized in preprocessing as hag_norm = hag_m / max_h.
        if pc[:, 6].max() * self.hag_max_m < 5:
            remove = True
            print(f'removed {point_file}')

        return remove


    def prepare_data(self, point_file):
        """
          Out dimensions of point cloud :
        0 - x normalized between -1 and 1
        1 - y normalized between -1 and 1
        2 - z normalized between 0 and 1
        3 - label
        4 - I
        5 - NDVI normalized between -1 and 1 -> [0,1]
        6 - HAG (already normalized by max HAG)
        7 - point ID

        :param point_file: path of file

        :return: torch tensor [points, dims]
        """
        xyz_raw = torch.Tensor()
        ids_raw = torch.Tensor()

        # with open(point_file, 'rb') as f:
        #     pc = torch.load(f)
        
        # Safely load the point cloud
        pc = self._safe_load_pc(point_file) # [points, 8]

        if not self.is_train:
            xyz_raw = pc[:, :3].clone()
            ids_raw = pc[:, 7].clone()

        pc = pc.to(torch.float32) # float32 es carrega les coordenades
        
        # Get number of unique points in subtile
        # n_unique_points = pc.shape[0]

        # Filter classes
        mask = ~torch.isin(pc[:, 3], torch.tensor(self.remove_classes, device=pc.device))
        pc = pc[mask]
        self._raise_if_empty(pc, point_file)
        
        if not self.is_train:
            xyz_raw = xyz_raw[mask]
            ids_raw = ids_raw[mask]

        # normalize axes between -1 and 1
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        
        # local z normalization
        pc[:, 2] = (pc[:, 2] - pc[:, 2].min()) / (pc[:, 2].max() - pc[:, 2].min())

        # make sure intensity and NDVI are in range (0,1)
        pc[:, 4] = torch.clamp(pc[:, 4], 0.0, 1.0)  
        pc[:, 5] = torch.clamp(pc[:, 5], 0.0, 1.0)  # ADDED

        # Sampling and Randperm
        num_existing_points = pc.shape[0]
        
        if num_existing_points >= self.n_points:
            # Randomly sample 4096 without replacement
            random_indices = torch.randperm(num_existing_points)[:self.n_points]
        else:
            # Fallback: if a cloud has fewer than 4096 points, sample with replacement
            random_indices = torch.randint(0, num_existing_points, (self.n_points,))
            
        pc = pc[random_indices, :]
            
        return pc
    

    def get_sampled_pc_below2m(self, pc):
        # check number of points below 2 meters in hag
        mask_low_pts = pc[:, 10] < 2/200.0
        if pc.shape[0] - mask_low_pts.sum().item() > 4000:
            # set to false three quarters of the True values in the mask_low_pts
            n_false= int(mask_low_pts.sum()*0.75)

            if pc.shape[0] - n_false > 8000:
                # print(f'Removed points, {n_false}, total points, {pc.shape[0]}')
                mask_low_pts[np.random.choice(np.where(mask_low_pts)[0], n_false)] = False
                # concatenate points of mask_low_pts==True and points hag >= 2 meters
                pc = np.concatenate([pc[mask_low_pts], pc[pc[:, 10] >= 2]], axis=0)

        return pc
    

    def get_labels_segmen(self, pointcloud):
        """
        Get labels for segmentation

        Segmentation labels with ground:
        0 -> ground (classes 2, 8, 75 )
        1 -> towers (classe 15)
        2 -> lines (classe 14)
        3 -> wind turbine (classe 68) 
        4 -> surrounding

        :param pointcloud: [num_points, dim]
        :return labels: classes of points [num_points]
        """

        segment_labels = pointcloud[:, 3]

        if self.is_train:
            # Remove small towers 
            mask = (segment_labels == 15.)  
            if 0 < mask.sum() < 10:  
                # plot_3d_legend(pointcloud, segment_labels, name=name, point_size=1, directory='figures', set_figsize=[10, 10])
                segment_labels[mask] = self.default_class  # class surr
            
            # Remove scattered cables 
            mask_lines = (segment_labels == 14.)  
            if 0 < mask_lines.sum() < 4:  
                # plot_3d_legend(pointcloud, segment_labels, name=name, point_size=1, directory='figures', set_figsize=[10, 10])
                segment_labels[mask_lines] = self.default_class  # class surr

        # Create an empty tensor filled with the default class
        final_labels = torch.full_like(segment_labels, self.default_class, dtype=torch.long)

        # Apply conditions using PyTorch masking
        final_labels[(segment_labels == 2) | (segment_labels == 8) | (segment_labels == 75)] = 0 # Terreny
        final_labels[segment_labels == 15] = 1 # Towers
        final_labels[segment_labels == 14] = 2 # Lines
        final_labels[segment_labels == 68] = 3 # Wind turbines

        return final_labels


class PointCloudTransform:
    def __init__(self, is_train=True, color_dropout=0.0):
        self.is_train = is_train
        self.color_dropout = color_dropout # Pass this in during initialization

    def __call__(self, pc):
        """
        Args:
            pc (torch.Tensor): Shape [N, features]
        Returns:
            pc (rotated and transposed)
        """
        # 1. Point Cloud Rotation (Only applied during training data augmentation)
        if self.is_train:
            # point cloud rotation
            pc[:, :3] = rotate_point_cloud_z(pc[:, :3])

        # 2. Transpose to match PointNet expected input [Features, Points]
        # In unbatched mode, it's [N, C] -> [C, N], so we swap dim 1 and 0
        pc = pc.transpose(1, 0)

        # 3. Color Dropout (Applied AFTER transpose so features are dim 0)
        if self.is_train and self.color_dropout > 0:
            if random.random() < self.color_dropout:
                # Features are now the first dimension, so we zero out indices 4 and 5
                pc[4:6, :] = 0
        
        return pc
    

class CAT3SamplingDataset(CAT3Dataset):

    def __init__(self,
                 task='segmentation',
                 n_points=None,
                 files=None,
                 fixed_num_points=True,
                 return_coord=False,
                 keep_labels=False,
                 filtered_paths_file=None,
                 remove_classes=[],
                 sample_below2m=False,
                 max_id=100_000_000,
                 get_views=False,
                 hag_max_m=200.0):

        super().__init__(task, n_points, files, fixed_num_points, hag_max_m=hag_max_m)
        self.n_points = n_points
        self.return_xyz = return_coord
        self.paths_files = files
        self.keep_labels = keep_labels # for easy ploting
        self.remove_classes = remove_classes
        self.sample_below2m = sample_below2m
        self.max_id = max_id
        self.get_views = get_views
        self.is_train = False  # Ensure this dataset is always in inference mode

        # Check files size and filter based on height
        if filtered_paths_file is not None:

            print(f'Num files before height filtering = {len(self.paths_files)}')

            filtered_files = []
            writer = None

            if filtered_paths_file is not None:
                # 1. Safely create the directory if it doesn't exist (fixed the path check)
                os.makedirs(os.path.dirname(filtered_paths_file), exist_ok=True)

                # 2. Open the file once, and do everything inside a single loop
                out_file = filtered_paths_file
                fid = open(out_file, 'a', newline='')
                writer = csv.writer(fid)

            try:
                for file in self.paths_files:
                    # Filter condition
                    if not self.check_file(file):
                        filtered_files.append(file)
                        if writer is not None:
                            writer.writerow([file])
            finally:
                if writer is not None:
                    fid.close()

            # 3. Update your class variable and print the final count
            self.paths_files = filtered_files
            print(f'Num files after height filtering = {len(self.paths_files)}')


    def __len__(self):
        return len(self.paths_files)
    

    def __getitem__(self, index):
        """
        :param index: index of the file
        :return: pc, labels, filename, ids, n_unique_pts, xyz
            out dims: x, y, HAG, I, NDVI, z [n_points, 6]
           
        """
        try:
            filename = self.paths_files[index]
            pc, xyz, ids, n_unique_pts = self.prepare_data(filename)

            labels = self.get_labels_segmen(pc.view(-1, pc.shape[2]))  # [n_points]

            # out dims: x, y, HAG, I, NDVI, z [samples, 4096, 6]
            pc_out = torch.cat((pc[:, :, :2], pc[:, :, 6:7],  pc[:, :, 4:6], pc[:, :, 2:3]), dim=2)

            return pc_out, labels, filename, ids, n_unique_pts, xyz
        except Exception as error:
            print(f"ERROR LLEGINT TILE {self.paths_files[index]}: {error}".upper(), flush=True)
            return self.__getitem__((index + 1) % len(self.paths_files))
        
    def _raise_if_empty(self, pc, point_file):
        if pc.shape[0] == 0:
            raise ValueError(f"EMPTY POINT CLOUD AFTER FILTERS: {point_file}")



    def prepare_data(self,
                     point_file):
        """
        Out dimensions of point cloud :
        0 - x normalized between -1 and 1
        1 - y normalized between -1 and 1
        2 - z normalized between 0 and 1
        3 - label
        4 - I
        5 - NDVI normalized between -1 and 1 -> [0,1]
        6 - HAG (already normalized by max HAG)
        7 - point ID
        
        :param point_file: path of file

        :return: 
        pc_samp: torch.Tensor [n_samp, points, dims]
        xyz: torch.Tensor [points, 3] real coordinates float64
        ids: torch.Tensor unique ids per point
        n_unique_points

        """
        xyz = torch.Tensor()
        ids_raw = torch.Tensor()

        with open(point_file, 'rb') as f:
            pc = torch.load(f) # torch.Size([154010, 9])

        xyz_raw = pc[:, :3].clone()
        ids_raw = pc[:, -1].clone()

        pc = pc.to(torch.float32) # float32 es carrega les coordenades
        
        # Get number of unique points in subtile
        n_unique_points = pc.shape[0]

        # Filter classes
        mask = ~torch.isin(pc[:, 3], torch.tensor(self.remove_classes, device=pc.device))
        pc = pc[mask]
        self._raise_if_empty(pc, point_file)
        
        xyz_raw = xyz_raw[mask]
        ids_raw = ids_raw[mask]

        # normalize axes between -1 and 1
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        
        # local z normalization
        pc[:, 2] = (pc[:, 2] - pc[:, 2].min()) / (pc[:, 2].max() - pc[:, 2].min())

        # make sure intensity and NDVI are in range (0,1)
        pc[:, 4] = torch.clamp(pc[:, 4], 0.0, 1.0)  # I
        pc[:, 5] = torch.clamp(pc[:, 5], 0.0, 1.0)  # NDVI ADDED

        # reformat point cloud into sampled sequence tensor
        pc_samp, ids, indices = get_sampled_sequence(pc, ids_raw, self.n_points) # torch.Size([23, 4096, 8]), 94208, 93904
        
        if self.return_xyz:
            xyz=xyz_raw[indices,:]
        
        return pc_samp, xyz, ids, n_unique_points


    def create_2d_cv_views(self, pc, image_size=256, sample_size=None):
         
        # normalize axes between 0 and 1
        pc[:, 0] = (pc[:, 0] +1) / 2
        pc[:, 1] = (pc[:, 1] +1) / 2

        # sample pc
        if sample_size and len(pc) > sample_size:
            pc = pc[np.random.choice(len(pc), sample_size, replace=False)]
 
        point_ids = pc[:, 11] # Store point IDs

        # Prepare coordinate projections
        coords = np.stack([
            (pc[:, [0, 1, 2]]),  # XY view -> use Z as value
            (pc[:, [0, 2, 1]]),  # XZ view -> use Y as value
            (pc[:, [1, 2, 0]])   # YZ view -> use X as value
        ], axis=0)  # Shape: (3, N, 3)

        views = np.zeros((3, image_size, image_size), dtype=np.float32)
        
        # Preallocate mapping: [3, N, 3] → for each view: [point_id, x, y]
        mappings = np.empty((3, coords.shape[1], 3), dtype=np.int32)  # [view, N, (id, x, y)]

        for i in range(3):
            x = ((coords[i, :, 0]) * (image_size - 1)).astype(int)
            y = (((1 - coords[i, :, 1])) * (image_size  - 1)).astype(int)
            values = coords[i, :, 2] * 255

            # # Use np.maximum to preserve max depth value if overlapping
            np.maximum.at(views[i], (y, x), values)

            # Fill mapping tensor
            mappings[i, :, 0] = point_ids        # point ID
            mappings[i, :, 1] = x                # x
            mappings[i, :, 2] = y                # y

        return views, mappings  # views: [3, H, W], mappings: [3, N, 3]  
