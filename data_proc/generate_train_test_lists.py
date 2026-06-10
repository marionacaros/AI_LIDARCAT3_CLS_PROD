import torch
from progressbar import progressbar
import os
import glob
import random
import json
import numpy as np

# ----------------------------------------- DATASET BLOCKS PARTITION  -----------------------------------------------

path_dict = 'dicts'

# set variables
path_1="/mnt/QPcotLIDev01/LiDAR/DL_preproc/LIDARCAT3-edicioTorres"
path_2="/dades/LIDAR/towers_detection/TER-edicioTorres"

o_path = 'train_test_files/Lv3Train_towers_80x80_augm3/'
augm = 3

if not os.path.exists(o_path):
    os.makedirs(o_path)

paths_pc = []
paths_towers = []
paths_lines = []
paths_wind = []
train_paths = []

paths_towers = paths_towers + glob.glob(path_1 + '/tower*pt')
paths_towers = paths_towers + glob.glob(path_2 + '/tower*pt')
print(f'Example train path: {paths_towers[0]}')
print(f'Example train path: {paths_towers[-1]}')

paths_pc = paths_pc + glob.glob(path_1 + '/pc*pt')
paths_pc = paths_pc + glob.glob(path_2 + '/pc*pt')
paths_lines = paths_lines + glob.glob(path_1 + '/line*pt')
paths_lines = paths_lines + glob.glob(path_2 + '/line*pt')
paths_wind = paths_wind + glob.glob(path_1 + '/wind*pt')
paths_wind = paths_wind + glob.glob(path_2 + '/wind*pt')

len_all = len(paths_pc) + len(paths_wind) + len(paths_lines) + len(paths_towers) 
print(f'files befor augm: {len_all}')

print(f'paths_towers: {len(paths_towers)}')
print(f'paths_pc: {len(paths_pc)}')
print(f'paths_lines: {len(paths_lines)}')
print(f'paths_wind: {len(paths_wind)}')
print('-- ratios --')
print(f'paths_towers: {round(len(paths_towers)/len_all *100,2)}%')
print(f'paths_pc: {round(len(paths_pc)/len_all *100,2)}%')
print(f'paths_lines: {round(len(paths_lines)/len_all *100,2)}%')
print(f'paths_wind: {round(len(paths_wind)/len_all *100,2)}%')

paths_all = paths_towers + paths_lines + paths_wind + paths_pc
# print(f'Example train path: {paths_all[0]}')

if augm>0:
    for i in range(augm):
        train_paths = train_paths + paths_towers
        train_paths = train_paths + paths_lines
        train_paths = train_paths + paths_wind
    train_paths = train_paths + paths_pc
    print(f'files after augm: {len(train_paths)}')

    paths_all = train_paths + paths_pc

    
# tiles= {'all': [], 'train': [], 'val': [], 'test': []}

# for file in paths_all:
#     s = file.split('_')[-2]  # Extract the block name, e.g. 440650
#     blockName = int(s[-6:])  # Extract just the block name from the path
#     file_name = file.split('/')[-1]  # Extract just the filename from the path

#     tiles['all'].append(blockName)

# tiles['all'] = list(set(tiles['all']))  # Remove duplicates

#-------------------------------------- # create dict with block names for each partition #------------------

# random.shuffle(tiles['all'])

# num_tiles = len(tiles['all'])
# num_train = int(num_tiles * 0.95)
# num_val = int(num_tiles * 0.025)

# tiles['train'] = tiles['all'][:num_train]
# tiles['val'] = tiles['all'][num_train:num_train + num_val]
# tiles['test'] = tiles['all'][num_train + num_val:]

# print(f'Num of tiles: {num_tiles}')
# print(f'Num of tiles in train: {len(tiles["train"])}')
# print(f'Num of tiles in val: {len(tiles["val"])}')
# print(f'Num of tiles in test: {len(tiles["test"])}')

# os.makedirs(path_dict, exist_ok=True)
# with open(path_dict + '/dataset_tiles_partition_LIDARCAT3towers.json', 'w') as f:
#     json.dump(tiles, f, indent=2)


# ------------------------------------ create textfile from dicts with names of files --------------------------------
# Create file objects for train, val, and test text files
train_file = open(o_path + 'train_files.txt', 'w')
val_file = open(o_path + 'val_files.txt', 'w')
test_file = open(o_path + 'test_files.txt', 'w')

with open(path_dict + '/dataset_tiles_partition_LIDARCAT3towers.json', 'r') as f:
    tiles = json.load(f)

for file in paths_all:
    s = file.split('_')[-2]  # Extract the block name, e.g. 440650
    blockName = int(s[-6:])  # Extract just the block name from the path
    # file_name = file.split('/')[-1]  # Extract just the filename from the path

    if blockName in set(tiles['train']):
        train_file.write( file + '\n')

    elif blockName in set(tiles['val']):
        val_file.write(file + '\n')

    elif blockName in set(tiles['test']):
        test_file.write(file + '\n')

# Close all the file objects
train_file.close()
val_file.close()
test_file.close()
