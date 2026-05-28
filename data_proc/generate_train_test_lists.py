from random import shuffle

from progressbar import progressbar
import os
import glob
import json

# ----------------------------------------- DATASET BLOCKS PARTITION  -----------------------------------------------

# set variables
# data_path="/dades/LIDAR/vehicle_detection/TERLIDAR-VEHICLES_withGround"
# data_path="/dades/LIDAR/vehicle_detection/TERLIDAR-VEHICLES_filtratUrba"
# data_path="/dades/LIDAR/vehicle_detection/TERLIDAR-VEHICLES_filtratUrbaBuffer30m_v2"
data_path='/dades/LIDAR/vehicle_detection/INFERENCIA-VEHICLES_filtratUrbaBuffer30m'

# o_path = 'train_test_files/terlidar_vehicles_25x25_augm3_halfReduced'
# o_path = 'train_test_files/terlidar_vehicles_25x25_urban'
# o_path = 'train_test_files/terlidar_vehicles_25x25_urbanBuffer30m_augm2' # HAG max = 50m
o_path = 'train_test_files/infer_vehicles_25x25_urbanBuffer30m' # HAG max = 50m

augm = 0
# dataset='TERLIDAR'
dataset='INF-VEHICLES'

if not os.path.exists(o_path):
    os.makedirs(o_path)

paths_pc = []
paths_cars = []
paths = []

paths_cars = paths_cars + glob.glob(data_path + '/vehicle_*pt')
paths_pc = paths_pc + glob.glob(data_path + '/pc_*pt')
shuffle(paths_pc)
paths_pc = paths_pc[: len(paths_pc) // 2]

len_all = len(paths_pc) + len(paths_cars) 
print(f'Num. total files before augm: {len_all}')

print(f'paths_cars: {len(paths_cars)}')
print(f'paths_pc: {len(paths_pc)}')
print('-- ratios --')
print(f'paths_cars: {round(len(paths_cars)/len_all *100)}%')
print(f'paths_pc: {round(len(paths_pc)/len_all *100)}%')

paths= paths_pc + paths_cars

if augm > 0:
    for i in range(augm):
        paths = paths + paths_cars
    print(f'Augmentation factor: x{augm}')    
    print(f'files after augm: {len(paths)}')

# ------------------------------------ create textfile from dicts with names of files --------------------------------

path_dict = 'dicts'

if dataset == 'TERLIDAR':
    with open(path_dict + '/dataset_blocks_partition_TERLIDAR.json', 'r') as f:
        blocks = json.load(f)

    print(f'Example train path: {paths[0]}')

    # Create file objects for train, val, and test text files
    train_file = open(os.path.join(o_path, 'train_files.txt'), 'w')
    val_file = open(os.path.join(o_path, 'val_files.txt'), 'w')
    test_file = open(os.path.join(o_path, 'test_files.txt'), 'w')

    # Iterate over the file paths
    for file in progressbar(paths):
        blockName = int(file.split('_')[-3])  # Extract the block name, e.g. 440650
        file_name = file.split('/')[-1]  # Extract just the filename from the path

        # Check which partition the file belongs to (train, val, or test)
        if blockName in blocks['train']:
            train_file.write( os.path.join(data_path, file_name) + '\n')

        elif blockName in blocks['val']:
            val_file.write(os.path.join(data_path, file_name) + '\n')

        elif blockName in blocks['test']:
            test_file.write(os.path.join(data_path, file_name) + '\n')

    # Close all the file objects
    train_file.close()
    val_file.close()
    test_file.close()

else:
    test_file = open(os.path.join(o_path, 'test_files.txt'), 'w')
    for file in progressbar(paths):
        file_name = file.split('/')[-1] # Extract just the filename from the path and change extension to .pt
        test_file.write(os.path.join(data_path, file_name) + '\n')
    test_file.close()