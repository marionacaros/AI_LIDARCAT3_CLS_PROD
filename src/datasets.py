import os
from utils.utils import *
import torch.utils.data as data
import torch
import numpy as np
import math
import logging
from utils.utils_plot import *
import os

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
                 use_z=False,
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
        self.min_ground_points = 400
        self.hag_clip = 10.0    # choose 3-10m to emphasize small objects

        
    def __len__(self):
        return len(self.paths_files)

    def __getitem__(self, index):
        """
        :param index: index of the file
            input dims: x, y, z, class, I, R, G, NIR, NDVI, HAG, point_ID, point_ID
        :return: pc: [n_points, 5], labels, filename
            out dims: x, y, log(HAG), z, I, G, B, NDVI, is_ground, hag_clip
        """
        filename = self.paths_files[index]
        pc = self.prepare_data(filename)

        default_class = 4 # classe Altres

        # get labels depending on task
        labels = self.get_labels_segmen(pc, default_class=default_class)
        # feat 7
        # pc = torch.cat((pc[:, :2], pc[:, 15:16], pc[:, 2:3], pc[:, 4:5], pc[:, 6:8], pc[:, 9:10], pc[:, 13:15]), dim=1)  
        # feat 4  out dims: x, y, log(HAG), I, NDVI, is_ground, hag_clip
        pc = torch.cat((pc[:, :2], pc[:, 15:16],  pc[:, 4:5], pc[:, 9:10], pc[:, 13:15]), dim=1)  

        return pc, labels, filename


    def check_file(self, point_file):
        """
        return: remove: boolean is True if max hag in point cloud < 5 meters or not enough points
        """
        remove = False

       
        return remove


    def prepare_data(self,
                     point_file,
                     train=True):
        """
        Out dimensions of point cloud :
        0 - x
        1 - y
        2 - z
        3 - label
        4 - I
        5 - red
        6 - green
        7 - blue
        8 - nir
        9 - ndvi
        10 - hag (already normalized by max HAG)
        11 - point id ix
        12 - post-filter/sample point index
        13 - is_ground
        14 - HAG clipped and normalized by clip value 
        15 - log(HAG)

        :param point_file: path of file
        Args:
            point_file (str): Path to a saved point cloud `.pt` file.
            train (bool): If True, function returns only the processed point
                cloud; if False it additionally returns `(pc, xyz, ids, n_unique_points)`.

        Returns:
            If `train` is True: torch.Tensor of shape [num_points, dims].
            If `train` is False: tuple `(pc, xyz, ids, n_unique_points)` where
                `pc` is the processed tensor, `xyz` contains original coordinates
                (if requested), `ids` are original point IDs and `n_unique_points`
                is the count of unique points in the raw file.
        """
        sample_pts = self.n_points
        xyz = torch.Tensor()

        with open(point_file, 'rb') as f:
            pc = torch.load(f)
        
        # Get number of unique points in subtile
        n_unique_points = pc.shape[0]
        
        # Ensure point cloud has 12 columns, pad with zeros if necessary
        if pc.shape[1] < 12:
            pad_size = 12 - pc.shape[1]
            pc = torch.cat([pc, torch.zeros(pc.shape[0], pad_size, device=pc.device)], dim=1)

        # store raw xyz
        if self.return_xyz:
            xyz = pc[:, :3].copy()

        pc = pc.to(torch.float32) # float32 es carrega les coordenades
        
        # Filter classes
        mask = ~torch.isin(pc[:, 3], torch.tensor(self.remove_classes, device=pc.device))
        pc = pc[mask]

        # normalize axes between -1 and 1
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        
        # local z normalization
        pc[:, 2] = (pc[:, 2] - pc[:, 2].min()) / (pc[:, 2].max() - pc[:, 2].min())

        ground_mask = (pc[:, 3] == 2) | (pc[:, 3] == 8) | (pc[:, 3] == 75)
        # add ground as feature
        is_ground = (ground_mask).unsqueeze(1).float()
        pc = torch.cat((pc, is_ground), dim=1)
        
        # make sure intensity and color are in range (0,1)
        pc[:, 4] = torch.clamp(pc[:, 4], 0.0, 1.0)  
        pc[:, 6] = torch.clamp(pc[:, 6], 0.0, 1.0)
        pc[:, 7] = torch.clamp(pc[:, 7], 0.0, 1.0)

        # clip and normalize by a chosen clip 
        hag = pc[:,10]  # meters (or already scaled); ensure units consistent
        hag_norm_clip = (np.clip(hag, 0.0, self.hag_clip) / self.hag_clip).unsqueeze(1).float() # 3-10m to emphasize small objects
        pc = torch.cat((pc, hag_norm_clip), dim=1)

        # log scale HAG
        hag = torch.clamp(hag, 0.0, 1.0)
        alpha = float(self.hag_log_alpha) if self.hag_log_alpha is not None else 20.0
        denom = math.log1p(alpha)
        log_hag = torch.log1p(alpha * hag) / denom
        pc = torch.cat((pc, log_hag.unsqueeze(1).float()), dim=1)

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

            # If there are still too many points, remove from top to bottom (highest z first).
            if pc.shape[0] > sample_pts:

                n_excess = pc.shape[0] - sample_pts
                # Exponential sampling on z: high points are more likely to be removed
                h_min = 0.08
                # recompute hag from the (possibly filtered) pc so indices match
                hag = pc[:, 10]
                h_max = hag.max()
                denom = (h_max - h_min).clamp(min=1e-6)
                alpha_exp = 10.0

                # candidate indices = points above threshold (>= 4m)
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
                
                keep_mask = torch.ones(pc.shape[0], dtype=torch.bool, device=pc.device)
                keep_mask[remove_top_indices] = False
                pc = pc[keep_mask]

        if train:
            # Remove small cars 
            mask = (pc[:, 3] == 64)  
            if 0 < mask.sum() < 10:  
                pc = pc[~mask]  # Remove these points from the point cloud

        # duplicate points if needed
        if self.fixed_num_points and pc.shape[0] < sample_pts:
            points_needed = sample_pts - pc.shape[0]
            rdm_list = torch.randint(0, pc.shape[0], (points_needed,))
            extra_points = pc[rdm_list, :]
            pc = torch.cat([pc, extra_points], dim=0)
        
        if train:
            return pc
        
        else:
            # Capture original point IDs (column 11) before any feature changes.
            if pc.shape[1] > 11:
                ids = torch.as_tensor(pc[:, 11].clone(), dtype=torch.int64)
        
            return pc, xyz, ids, n_unique_points
    

    def add_noise(self, points, num_points=3000):
        """
        Add synthetic noise to the point cloud
        Number of noise points (class=104) in original point clouds of 80x80m is in range 2000-5000 pts
        :param points: [n_points, 12]
        :param num_points: number of points to add noise
        :return: points with noise [n_points, 3]
        """
        # Generate noise for all features
        noise = torch.rand(num_points, points.shape[1])  # Values between 0 and 1

        # Modify feature 4 and 10 to have noise between 0 and 0.1
        noise[:, 4] *= 0.1  
        noise[:, 10] *= 0.1  

        # Concatenate noise as new points
        points_with_noise = torch.cat((points, noise), dim=0)  # Shape [original_n + num_points, 12]

        return points_with_noise


    def get_labels_segmen(self, pointcloud, default_class=4):
        """
        Get labels for segmentation

        Segmentation labels with ground:
        0  Terreny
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
        
        result[(segment_labels == 2) | (segment_labels == 8) | (segment_labels == 75)] = 0      # Terreny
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
                 hag_log_alpha = None
                 ):

        super().__init__(task, n_points, files, fixed_num_points)
        self.n_points = n_points
        self.return_xyz = return_coord
        self.paths_files = files
        self.remove_classes = remove_classes
        self.max_id = max_id
        self.hag_log_alpha = hag_log_alpha

            
    def __len__(self):
        return len(self.paths_files)
    

    def __getitem__(self, index):
        """
        :param index: index of the file
            input dims: x, y, z, class, I, R, G, NIR, NDVI, HAG, point_ID

        :return: 
        pc: [n_points, dims]  out dims: x, y, log(HAG), z, I, G, B, NDVI,  is_ground, hag_clip 
        labels: [n_points]
        filename: str
        ids: [n_points]
        xyz: [n_points, 3]
           
        """
        filename = self.paths_files[index]

        pc, xyz, ids, _ = self.prepare_data(filename, train=False)  # pc: [n_points, 14]

        default_class = 4

        # get labels depending on num classes and dataset
        labels = self.get_labels_segmen(pc, default_class=default_class)  # [n_points]

        # feat 7
        pc = torch.cat((pc[:, :2], pc[:, 15:16], pc[:, 2:3], pc[:, 4:5], pc[:, 6:8], pc[:, 9:10], pc[:, 13:15]), dim=1)  
        # feat 4  out dims: x, y, log(HAG), I, NDVI, is_ground, hag_clip
        # pc = torch.cat((pc[:, :2], pc[:, 15:16],  pc[:, 4:5], pc[:, 9:10], pc[:, 13:15]), dim=1)  

        # old
        # pc = torch.cat((pc[:, :2], pc[:, 10:11], pc[:, 2:3], pc[:, 4:5], pc[:, 6:8], pc[:, 9:10], pc[:, 13:15]), dim=1)  # [n_points, 8]

        return pc, labels, filename, ids, xyz


    # def prepare_data(self,
    #                  point_file):
    #     """
    #     Out dimensions of point cloud :
    #     0 - x
    #     1 - y
    #     2 - z
    #     3 - label
    #     4 - I
    #     5 - red
    #     6 - green
    #     7 - blue
    #     8 - nir
    #     9 - ndvi
    #     10 - hag (height above ground)
    #     11 - point ID (TODO remove)
    #     12 - after sampling point ID 
    #     13 - is_ground
    #     14 - HAG clipped and normalized by clip value 

    #     :param point_file: path of file

    #     :return: torch tensor [points, dims], xyz, point IDs, n_unique_pts
    #     """
    #     xyz = torch.Tensor()
    #     sample_pts = self.n_points

    #     with open(point_file, 'rb') as f:
    #         pc = torch.load(f)
        
    #     # # Ensure point cloud has 12 columns, pad with zeros if necessary
    #     # if pc.shape[1] < 12:
    #     #     pad_size = 12 - pc.shape[1]
    #     #     pc = torch.cat([pc, torch.zeros(pc.shape[0], pad_size, device=pc.device)], dim=1)

    #     # remove classes
    #     pc = pc[~torch.isin(pc[:, 3], torch.tensor(self.remove_classes, device=pc.device))]


    #     if self.return_xyz:
    #         xyz = pc[:, :3].clone()
        
    #     # Get number of unique points in subtile
    #     n_unique_points = pc.shape[0]

    #     # normalize x and y between -1 and 1
    #     pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
    #     pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        
    #     # local z normalization
    #     pc[:, 2] = (pc[:, 2] - pc[:, 2].min()) / (pc[:, 2].max() - pc[:, 2].min())

    #     ground_mask = (pc[:, 3] == 2) | (pc[:, 3] == 8) | (pc[:, 3] == 75)
    #     # add ground as feature
    #     is_ground = (ground_mask).unsqueeze(1).float()
    #     pc = torch.cat((pc, is_ground), dim=1)

    #     # make sure intensity and color are in range (0,1)
    #     pc[:, 4] = torch.clamp(pc[:, 4], 0.0, 1.0)  
    #     pc[:, 6] = torch.clamp(pc[:, 6], 0.0, 1.0)
    #     pc[:, 7] = torch.clamp(pc[:, 7], 0.0, 1.0)

    #     # Force pc to float32
    #     pc = torch.as_tensor(pc).float()

    #     # clip and normalize by a chosen clip 
    #     hag = pc[:,10]  # meters (or already scaled); ensure units consistent
    #     HAG_clip = self.hag_clip    # 3-10m to emphasize small objects
    #     HAG_c = (np.clip(hag, 0.0, HAG_clip) / HAG_clip).unsqueeze(1).float()
    #     pc = torch.cat((pc, HAG_c), dim=1)

    #     # log scale HAG
    #     hag = torch.clamp(hag, 0.0, 1.0)
    #     alpha = float(self.hag_log_alpha) if self.hag_log_alpha is not None else 20.0
    #     denom = math.log1p(alpha)
    #     pc[:, 10] = torch.log1p(alpha * hag) / denom

    #     # SAMPLING STRATEGY:
    #     if self.fixed_num_points and pc.shape[0] > sample_pts:
    #         # Keep at most 400 ground points (LAS classes 2, 8, 75).
    #         ground_indices = torch.where(ground_mask)[0]
    #         if ground_indices.numel() > self.min_ground_points:
    #             n_excess = pc.shape[0] - sample_pts
    #             n_ground_to_remove = min(ground_indices.numel() - self.min_ground_points, n_excess)
    #             remove_ground_indices = ground_indices[torch.randperm(ground_indices.numel())[:n_ground_to_remove]]
    #             keep_mask = torch.ones(pc.shape[0], dtype=torch.bool, device=pc.device)
    #             keep_mask[remove_ground_indices] = False
    #             pc = pc[keep_mask]

    #         # If there are still too many points, remove from top to bottom (highest z first).
    #         if pc.shape[0] > sample_pts:
    #             n_excess = pc.shape[0] - sample_pts
    #             # Exponential sampling on z: high points are more likely to be removed                
    #             z_vals = pc[:, 2]
    #             z_min, z_max = 0.08, z_vals.max() # min 4 meters to avoid removing all points in very flat blocks
    #             z_norm = (z_vals - z_min) / (z_max - z_min + 1e-8)
    #             alpha_exp = 3.0
    #             z_weights = torch.exp(alpha_exp * z_norm)
    #             remove_top_indices = torch.multinomial(z_weights, n_excess, replacement=False)
    #             keep_mask = torch.ones(pc.shape[0], dtype=torch.bool, device=pc.device)
    #             keep_mask[remove_top_indices] = False
    #             pc = pc[keep_mask]
            
    #     # Remove small cars 
    #     mask = (pc[:, 3] == 64)  
    #     if 0 < mask.sum() < 10:  
    #         pc = pc[~mask]  # Remove these points from the point cloud

    #     # duplicate points if needed
    #     if self.fixed_num_points and pc.shape[0] < sample_pts:
    #         points_needed = sample_pts - pc.shape[0]
    #         rdm_list = torch.randint(0, pc.shape[0], (points_needed,))
    #         extra_points = pc[rdm_list, :]
    #         pc = torch.cat([pc, extra_points], dim=0)
        
    #     # Capture original point IDs (column 11) before any feature changes.
    #     if pc.shape[1] > 11:
    #         ids = torch.as_tensor(pc[:, 11].clone(), dtype=torch.int64)
       
    #     return pc, xyz, ids, n_unique_points


    def create_2d_cv_views(self, pc, image_size=256, sample_size=None):
         
        # normalize axes between 0 and 1
        pc[:, 0] = (pc[:, 0] +1) / 2
        pc[:, 1] = (pc[:, 1] +1) / 2

        # sample pc
        if sample_size and len(pc) > sample_size:
            indices = torch.randperm(len(pc))[:sample_size]
            pc = pc[indices]
 
        point_ids = pc[:, 11] # Store point IDs

        # Prepare coordinate projections
        coords = torch.stack([
            pc[:, [0, 1, 2]],  # XY view -> use Z as value
            pc[:, [0, 2, 1]],  # XZ view -> use Y as value
            pc[:, [1, 2, 0]]   # YZ view -> use X as value
        ], dim=0)  # Shape: (3, N, 3)

        views = torch.zeros((3, image_size, image_size), dtype=torch.float32)
        
        # Preallocate mapping: [3, N, 3] → for each view: [point_id, x, y]
        mappings = torch.empty((3, coords.shape[1], 3), dtype=torch.int32)  # [view, N, (id, x, y)]

        for i in range(3):
            x = ((coords[i, :, 0]) * (image_size - 1)).astype(int)
            y = (((1 - coords[i, :, 1])) * (image_size  - 1)).astype(int)
            values = coords[i, :, 2] * 255

            # # Use torch.maximum to preserve max depth value if overlapping
            views[i, y, x] = torch.maximum(views[i, y, x], torch.tensor(values, dtype=torch.float32))

            # Fill mapping tensor
            mappings[i, :, 0] = point_ids        # point ID
            mappings[i, :, 1] = x                # x
            mappings[i, :, 2] = y                # y

        return views, mappings  # views: [3, H, W], mappings: [3, N, 3]  





# ############################################ Barlow Twins Dataset #################################################


class BarlowTwinsDatasetWithGround(data.Dataset):
    NUM_CLASSIFICATION_CLASSES = 2
    POINT_DIMENSION = 3

    def __init__(self, dataset_folder,
                 task='classification',
                 number_of_points=None,
                 files=None,
                 fixed_num_points=True,
                 c_sample=False,
                 use_ground=True):
        self.dataset_folder = dataset_folder
        self.task = task
        self.use_ground = use_ground
        self.n_points = number_of_points
        self.files = files
        self.fixed_num_points = fixed_num_points
        self.classes_mapping = {}
        self.constrained_sampling = c_sample
        self.paths_files = [os.path.join(self.dataset_folder, f) for f in self.files]

    def __len__(self):
        return len(self.paths_files)

    def __getitem__(self, index):
        """
        :param index: index of the file
        :return: pc: [n_points, dims], labels:[n_points], filename:[n_points]
        """
        filename = self.paths_files[index]
        pc = self.prepare_data(filename,
                               self.n_points,
                               fixed_num_points=self.fixed_num_points,
                               constrained_sample=self.constrained_sampling,
                               ground=self.use_ground)

        # pc size [2048,14]
        if self.task == 'segmentation':
            labels = self.get_labels_segmnetation(pc)
        else:  # elif self.task == 'classification':
            labels = self.get_labels_classification(self.classes_mapping[self.files[index]])
        pc = np.concatenate((pc[:, :3], pc[:, 4:10]), axis=1)
        return pc, labels, filename

    @staticmethod
    def prepare_data(point_file,
                     number_of_points=None,
                     fixed_num_points=True,
                     constrained_sample=False,
                     ground=True):

        with open(point_file, 'rb') as f:
            pc = torch.load(f).numpy()  # [points, dims]

        # remove not classified points
        # pc = pc[pc[:, 3] != 1]
        # remove ground
        if not ground:
            pc = pc[pc[:, 3] != 2]
            pc = pc[pc[:, 3] != 8]
            pc = pc[pc[:, 3] != 13]

        # if constrained sampling -> get points labeled for sampling
        if constrained_sample:
            pc = pc[pc[:, 11] == 1]  # should be flag of position 11

        # random sample points if fixed_num_points
        if fixed_num_points and pc.shape[0] > number_of_points:
            sampling_indices = np.random.choice(pc.shape[0], number_of_points)
            pc = pc[sampling_indices, :]

        # duplicate points if needed
        elif fixed_num_points and pc.shape[0] < number_of_points:
            points_needed = number_of_points - pc.shape[0]
            rdm_list = np.random.randint(0, pc.shape[0], points_needed)
            extra_points = pc[rdm_list, :]
            pc = np.concatenate([pc, extra_points], axis=0)

        # normalize axes between -1 and 1
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        # normalize height
        # pc[:, 2] = pc[:, 10] / 2  # HAG
        # pc[:, 2] = np.clip(pc[:, 2], 0.0, 1.0)

        pc = torch.from_numpy(pc)
        return pc

    @staticmethod
    def get_labels_segmnetation(pointcloud):
        """
        Get labels for segmentation

        Segmentation labels:
        0 -> Other infrastructure
        1 -> power lines
        2 -> med-high veg
        3 -> low vegetation
        4 -> ground

        :param pointcloud: [n_points, dim]
        :return labels: points with categories to segment or classify
        """
        segment_labels = pointcloud[:, 3]

        segment_labels[segment_labels == 15] = 100  # tower
        segment_labels[segment_labels == 14] = 100  # lines
        segment_labels[segment_labels == 18] = 100  # other towers

        segment_labels[segment_labels == 4] = 200  # med veg
        segment_labels[segment_labels == 5] = 200  # high veg
        segment_labels[segment_labels == 1] = 200  # not classified
        segment_labels[segment_labels == 3] = 300  # low veg

        segment_labels[segment_labels == 2] = 400  # ground
        segment_labels[segment_labels == 8] = 400  # ground
        segment_labels[segment_labels == 7] = 400  # ground
        segment_labels[segment_labels == 13] = 400  # ground

        segment_labels[segment_labels < 100] = 0  # infrastructure
        segment_labels = (segment_labels / 100)

        labels = segment_labels.type(torch.LongTensor)  # [2048, 5]
        return labels

    @staticmethod
    def get_labels_classification(point_cloud_class):
        """
        Classification labels:
        0 -> No tower (negative)
        1 -> Tower (positive)

        :param point_cloud_class:
        :return:
        """
        labels = point_cloud_class

        return labels


class BarlowTwinsDataset(data.Dataset):
    NUM_CLASSIFICATION_CLASSES = 2
    # 0 -> no tower
    # 1 -> tower
    POINT_DIMENSION = 3

    def __init__(self, dataset_folder,
                 task='classification',
                 number_of_points=None,
                 files=None,
                 fixed_num_points=True,
                 c_sample=False,
                 use_ground=False,
                 no_labels=False):

        self.dataset_folder = dataset_folder
        self.task = task
        self.use_ground = use_ground
        self.n_points = number_of_points
        self.files = files
        self.no_labels = no_labels
        self.fixed_num_points = fixed_num_points
        self.classes_mapping = {}
        self.constrained_sampling = c_sample
        self.paths_files = [os.path.join(self.dataset_folder, f) for f in self.files]

    def __len__(self):
        return len(self.paths_files)

    def __getitem__(self, index):
        """
        :param index: index of the file
        :return: pc: [n_points, dims], labels, filename
        """
        filename = self.paths_files[index]
        pc = self.prepare_data(filename,
                               self.n_points,
                               fixed_num_points=self.fixed_num_points,
                               constrained_sample=self.constrained_sampling,
                               ground=self.use_ground)
        # pc size [2048,14]
        if self.task == 'segmentation':
            labels = self.get_labels_segmen(pc)
        else:  # if self.task == 'classification':
            labels = self.get_labels_classification(pc)
        pc = np.concatenate((pc[:, :3], pc[:, 4:10]), axis=1)  # pc size [2048,9]

        return pc, labels, filename

    @staticmethod
    def prepare_data(point_file,
                     number_of_points=None,
                     fixed_num_points=True,
                     constrained_sample=False,
                     ground=True):

        with open(point_file, 'rb') as f:
            pc = torch.load(f).numpy()  # [points, dims]
            # pc = pickle.load(f).astype(np.float32)  # [17434, 14]

        # remove not classified points
        pc = pc[pc[:, 3] != 1]

        # remove ground
        if not ground:
            pc = pc[pc[:, 3] != 2]
            pc = pc[pc[:, 3] != 8]
            pc = pc[pc[:, 3] != 13]

        # if constrained sampling -> get points labeled for sampling
        if constrained_sample:
            pc = pc[pc[:, 11] == 1]  # should be flag of position 11

        # random sample points if fixed_num_points
        if fixed_num_points and pc.shape[0] > number_of_points:
            sampling_indices = np.random.choice(pc.shape[0], number_of_points)
            pc = pc[sampling_indices, :]

        # duplicate points if needed
        elif fixed_num_points and pc.shape[0] < number_of_points:
            points_needed = number_of_points - pc.shape[0]
            rdm_list = np.random.randint(0, pc.shape[0], points_needed)
            extra_points = pc[rdm_list, :]
            pc = np.concatenate([pc, extra_points], axis=0)

        # normalize axes between -1 and 1
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1
        # Z normalization up to 50 m
        pc[:, 2] = pc[:, 10] / 2  # HAG
        pc[:, 2] = np.clip(pc[:, 2], 0.0, 1.0)

        pc = torch.from_numpy(pc)
        return pc

    @staticmethod
    def get_labels_segmen(pointcloud):
        """
        Get labels for segmentation

        Segmentation labels:
        0 -> all infrastructure
        1 -> pylon
        2 -> power lines
        3 -> low veg
        4 -> med-high vegetation
        5 -> roofs and objects over roofs

        :param pointcloud: [n_points, dim]
        :return labels: points with categories to segment or classify
        """
        segment_labels = pointcloud[:, 3]

        segment_labels[segment_labels == 15] = 100  # tower
        segment_labels[segment_labels == 14] = 200  # lines
        segment_labels[segment_labels == 18] = 100  # other towers

        segment_labels[segment_labels == 3] = 300  # low veg
        segment_labels[segment_labels == 4] = 400  # med veg
        segment_labels[segment_labels == 5] = 400  # high veg
        segment_labels[segment_labels == 1] = 400  # undefined

        segment_labels[segment_labels == 6] = 500  # roof
        segment_labels[segment_labels == 17] = 500  # objects over roofs

        segment_labels[segment_labels < 100] = 0  # all infrastructure
        segment_labels = (segment_labels / 100)

        labels = segment_labels.type(torch.LongTensor)  # [2048, 5]
        return labels

    @staticmethod
    def get_labels_classification(pointcloud):
        """
        Classification labels:
        0 -> Only vegetation in point cloud
        1 -> Power lines and other towers
        2 -> Buildings and Infrastructure

        :param pointcloud:
        :return:
        """
        # if not self.no_labels:
        unique, counts = np.unique(pointcloud[:, 3].cpu().numpy().astype(int), return_counts=True)
        dic_counts = dict(zip(unique, counts))

        # power lines and other towers
        if 15 in dic_counts.keys():
            labels = 1
        elif 14 in dic_counts.keys():
            labels = 1
        elif 18 in dic_counts.keys():
            labels = 1
        # buildings and infrastructures
        elif 6 in dic_counts.keys():
            labels = 2
        elif 16 in dic_counts.keys():
            labels = 2
        elif 17 in dic_counts.keys():
            labels = 2
        elif 19 in dic_counts.keys():
            labels = 2
        elif 22 in dic_counts.keys():
            labels = 2
        # vegetation
        else:
            labels = 0

        return labels


##### -------------------------------------------- DALES DATASET ---------------------------------------------------

class DalesDataset(data.Dataset):

    def __init__(self,
                 files,
                 task='segmentation',
                 number_of_points=None,
                 fixed_num_points=True,
                 get_centroids=False,
                 check_pts_files=False,
                 use_all_labels=False):
        
        self.files = files
        self.task = task
        self.number_of_points = number_of_points
        self.fixed_num_points = fixed_num_points
        self.get_centroids = get_centroids
        self.use_all_labels = use_all_labels

        if check_pts_files:
            self.files = self._check_files()
            

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        """
        :param index: index of the file
        :return:
                pc: float Tensor [n_points, 5]
                labels: float Tensor
                filename: str
        """
        filename = self.files[index]
        pc = self.prepare_data(filename)

        if self.use_all_labels:
            labels = self.get_all_labels(pc[:,3])
        else:
            labels = self.get_labels(pc[:,3])

        pc = torch.cat((pc[:, :3], pc[:, 4:6]), dim=1)

        # Get cluster centroids
        if self.get_centroids:
            centroids = self.get_cluster_centroid(pc)
            return pc, labels, filename, centroids

        return pc, labels, filename

    def _check_files(self):
        checked_paths = []
        counter = 0
        for point_file in self.files:
            with open(point_file, 'rb') as f:
                pc = torch.load(f)

            if pc.shape[0] > 1024:
                checked_paths.append(point_file)
            else:
                print(point_file)
                counter += 1
        print(f'Number of discarded files (<1024p): {counter}')
        return checked_paths

    def prepare_data(self,
                     point_file):
        """
        point cloud dims: x, y, z, classification, return_num, num_of_returns

        :param point_file: str path to file
        :return: pc tensor
        """

        with open(point_file, 'rb') as f:
            pc = torch.load(f)  # [points, dims]

        if self.fixed_num_points and pc.shape[0] > self.number_of_points:
            sampling_indices = torch.randperm(pc.shape[0])[:self.number_of_points]
            pc = pc[sampling_indices, :]
        
        # duplicate points if needed
        elif self.fixed_num_points and pc.shape[0] < self.number_of_points:
            points_needed = self.number_of_points - pc.shape[0]
            rdm_list = torch.randint(0, pc.shape[0], (points_needed,))
            extra_points = pc[rdm_list, :]
            pc = torch.cat([pc, extra_points], dim=0)

        # Normalize x,y between -1 and 1
        pc = self.pc_normalize_neg_one(pc)
        # normalize z between 0 1
        pc[:, 2] = pc[:, 2] / 200.
        pc[:, 2] = torch.clamp(pc[:, 2], 0., 1.0)
        # normalize return number between 0 1
        pc[:, 4] = pc[:, 4] / 7.
        # normalize number of returns between 0 1
        pc[:, 5] = pc[:, 5] / 7.

        return pc

    @staticmethod
    def pc_normalize_neg_one(pc):
        """
        Normalize between -1 and 1
        [npoints, dim]
        """
        pc[:, 0] = 2 * ((pc[:, 0] - pc[:, 0].min()) / (pc[:, 0].max() - pc[:, 0].min())) - 1  # x
        pc[:, 1] = 2 * ((pc[:, 1] - pc[:, 1].min()) / (pc[:, 1].max() - pc[:, 1].min())) - 1  # y
        return pc

    @staticmethod
    def get_cluster_centroid(pc):
        """
        :param pc: point cloud (n_p, dims, n_clusters) i.e.(2048,5,9)
        :return:
        """
        mean_x = pc[:, 0, :].mean(0)  # [1, n_clusters]
        mean_y = pc[:, 1, :].mean(0)  # [1, n_clusters]

        centroids = torch.stack([mean_x, mean_y], dim=0)
        return centroids

    @staticmethod
    def get_labels(seg_labels):
        """
        Inputs segmentation labels: categories: ground(1), vegetation(2), cars(3), trucks(4), power lines(5), fences(6), poles(7) and buildings(8).

        Output segmentation labels:
        0 -> other
        1 -> ground
        2 -> poles
        3 -> power lines

        :param pc: [n_points]
        :return labels: points with categories to segment or classify
        """

        conditions = [
            (seg_labels == 0) |  (seg_labels == 6) | (seg_labels == 8)  |  (seg_labels == 3) |  (seg_labels == 4) | (seg_labels == 2),
            (seg_labels == 1),
            (seg_labels == 7),
            (seg_labels == 5),
            
        ]
        choices = [0, 1, 2, 3]
        result = torch.zeros_like(seg_labels, dtype=torch.long)
        for cond, choice in zip(conditions, choices):
            result[cond] = choice
        seg_labels = result

        return seg_labels 
    
    @staticmethod
    def get_all_labels(seg_labels):
        """
        Inputs segmentation labels: categories: ground(1), vegetation(2), cars(3), trucks(4), power lines(5), fences(6), poles(7) and buildings(8).

        Output segmentation labels:
        0 -> other
        1 -> ground
        2 -> poles
        3 -> power lines
        4 -> veg
        5 -> buildings
        6 -> cars and trucks

        :param pc: [n_points]
        :return labels: points with categories to segment or classify
        """

        conditions = [
            (seg_labels == 0) | (seg_labels == 6),
            (seg_labels == 1),
            (seg_labels == 7),
            (seg_labels == 5),
            (seg_labels == 2),
            (seg_labels == 8),
            (seg_labels == 3) | (seg_labels == 4),
        ]
        choices = [-1, 0, 1, 2, 3, 4, 5]
        result = torch.full_like(seg_labels, -1, dtype=torch.long)
        for cond, choice in zip(conditions, choices):
            result[cond] = choice
        seg_labels = result

        return seg_labels 


class DalesSamplingDataset(DalesDataset):

    def __init__(self,
                 files,
                 task='segmentation',
                 number_of_points=None,
                 fixed_num_points=True,
                 get_centroids=False,
                 check_pts_files=False,
                 keep_labels=False,
                 use_all_labels=False):
        
        self.files = files
        self.task = task
        self.n_points = number_of_points
        self.fixed_num_points = fixed_num_points
        self.get_centroids = get_centroids
        self.last_id = 0  # Inicializar el último ID usado
        self.keep_labels = keep_labels
        self.use_all_labels = use_all_labels

        if check_pts_files:
            self.files = self._check_files()
            

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        """
        :param index: index of the file
        :return:
                pc: float Tensor [n_points, 5]
                labels: float Tensor
                filename: str
        """
        filename = self.files[index]
        pc, ids = self.prepare_data(filename)

        pc_labels = pc.view(-1, pc.shape[2])

        if self.use_all_labels:
            labels = self.get_all_labels(pc_labels[:,3])
        else:
            labels = self.get_labels(pc_labels[:,3])

        # for plotting
        if self.keep_labels:
            # Extract segment labels (the 3rd dimension slice) -> shape [6, 8000]
            ini_labels = pc[:, :, 3].view(-1)
            if self.use_all_labels:
                seg_labels = self.get_all_labels(ini_labels)
            else:
                seg_labels = self.get_labels(ini_labels)
            seg_labels = torch.FloatTensor(seg_labels)

            # Assign the modified segment labels back to the original tensor
            pc[:, :, 3] = seg_labels.view(-1, pc.shape[1])
            pc = torch.cat((pc[:, :, :3], pc[:, :, 4:6], pc[:, :, 3].unsqueeze(2)), dim=2)
        
        else:
            pc = torch.cat((pc[:, :, :3], pc[:, :, 4:6]), dim=2)

        # Get cluster centroids
        if self.get_centroids:
            centroids = self.get_cluster_centroid(pc)
            return pc, labels, filename, centroids

        return pc, labels, filename, ids
    
    def prepare_data(self,
                     point_file):
        """
        point cloud dims: x, y, z, classification, return_num, num_of_returns

        :param point_file: str path to file
        :return: pc tensor
        """

        with open(point_file, 'rb') as f:
            pc_ = torch.load(f)  # [points, dims]

        # Normalize x,y between -1 and 1
        pc = self.pc_normalize_neg_one(pc_)
        # normalize z between 0 1
        pc[:, 2] = pc[:, 2] / 200.
        pc[:, 2] = torch.clamp(pc[:, 2], 0., 1.0)
        # normalize return number between 0 1
        pc[:, 4] = pc[:, 4] / 7.
        # normalize number of returns between 0 1
        pc[:, 5] = pc[:, 5] / 7.

        # generate unique id per point
        num_points = pc.shape[0]
        ids = torch.arange(0, num_points, dtype=torch.float32)

        # reformat point cloud into sampled sequence tensor
        pc_samp, ids, indices = get_sampled_sequence(pc, ids, self.n_points)  # [batch, n_points, n_feat]

        # pc_samp = pc[None,:,:]

        return pc_samp, ids