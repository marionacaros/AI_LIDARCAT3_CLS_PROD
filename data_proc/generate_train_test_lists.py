import os
import glob
import random
import json

# ----------------------------------------- DATASET BLOCKS PARTITION  -----------------------------------------------

path_dict = 'dicts'

# set variables
path_1="/dades/LIDAR/towers_detection/TRAIN_Ter_80x80_s10_p8k_f32"
path_2="/dades/LIDAR/towers_detection/TRAIN_Lv3_80x80_s10_p8k_f32"
# path_1='/mnt/QPcotLIDev01/LiDAR/DL_preproc/TRAIN_LIDARCAT3_NoEdif_80x80_s10_p4k_f32'
# path_2='/mnt/QPcotLIDev01/LiDAR/DL_preproc/TRAIN_Ter_NoEdif_80x80_s10_p4k_f32'

augm = 6

o_path = 'train_test_files/Lv3Train_towers_80x80_augm'+str(augm)+'/'
# o_path = 'train_test_files/NoEdif_train_towers_80x80_augm'+str(augm)+'/'
print(f'Output path: {o_path}')

if not os.path.exists(o_path):
    os.makedirs(o_path)

paths_pc = []
paths_towers = []
paths_lines = []
paths_wind = []
train_paths = []

for path in [path_1, path_2]:
    if not os.path.exists(path):
        print(f'Path {path} does not exist. Please check the path and try again.')
    else:
        paths_towers = paths_towers + glob.glob(path + '/tower*pt')
        paths_pc = paths_pc + glob.glob(path + '/pc*pt')
        paths_lines = paths_lines + glob.glob(path + '/line*pt')
        paths_wind = paths_wind + glob.glob(path + '/wind*pt')
        print(f'Example train path: {paths_towers[-1]}')

# remove 60% of pc without objects to fasten training
random.shuffle(paths_pc)

len_all = len(paths_pc) + len(paths_wind) + len(paths_lines) + len(paths_towers) 
print(f'files before augmentation: {len_all}')
print(f'paths_towers: {len(paths_towers)}')
print(f'paths_lines: {len(paths_lines)}')
print(f'paths_wind: {len(paths_wind)}')
print(f'paths_pc: {len(paths_pc)}')
paths_pc_all = paths_pc  # all pc windows, kept for test_all_files.txt
paths_pc = paths_pc[:int(len(paths_pc)*0.4)]
print(f'paths_pc after reduction: {len(paths_pc)}')

paths_all = paths_towers + paths_lines + paths_wind + paths_pc

# windows with objects are repeated augm times (at least once)
for i in range(max(augm, 1)):
    train_paths = train_paths + paths_towers
    train_paths = train_paths + paths_lines
    train_paths = train_paths + paths_wind 
train_paths = train_paths + paths_pc
print(f'files after augmentation and pc reduction: {len(train_paths)}')

len_all = len(train_paths)

print('Ratios:')
print(f'paths_towers: {round(len(paths_towers * max(augm, 1))/len_all *100,2)}%')
print(f'paths_lines: {round(len(paths_lines * max(augm, 1))/len_all *100,2)}%')
print(f'paths_wind: {round(len(paths_wind * max(augm, 1))/len_all *100,2)}%')
print(f'paths_pc: {round(len(paths_pc)/len_all *100,2)}%')

# Dict creation with block names for each partition
tiles= {'all': [], 'train': [], 'val': [], 'test': []}

for file in paths_all:
    s = file.split('_')[-2]  # Extract the block name, e.g. 440650
    blockName = int(s[-6:])  # Extract just the block name from the path
    file_name = file.split('/')[-1]  # Extract just the filename from the path

    # tiles['all'].append(blockName)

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
with open(path_dict + '/dataset_tiles_partition_LIDARCAT3towers.json', 'r') as f:
    tiles = json.load(f)
test_tiles = set(tiles['test'])


def is_test_file(file):
    s = file.split('_')[-2]  # Extract the block name, e.g. 440650
    blockName = int(s[-6:])  # Extract just the block name from the path
    return blockName in test_tiles


# train_files.txt: augmented windows of train tiles (val tiles are also used for training)
# test_files.txt: windows of test tiles with the same pc reduction, used as validation during training
# test_all_files.txt: all windows of test tiles (no pc reduction), used by src/test_towers_segmentation.py
paths_objects = paths_towers + paths_lines + paths_wind
train_list = [file for file in train_paths if not is_test_file(file)]
test_list = [file for file in paths_all if is_test_file(file)]
test_all_list = [file for file in paths_objects + paths_pc_all if is_test_file(file)]

for name, files_list in [('train_files.txt', train_list),
                         ('test_files.txt', test_list),
                         ('test_all_files.txt', test_all_list)]:
    with open(o_path + name, 'w') as out_file:
        for file in files_list:
            out_file.write(file + '\n')

print(f'Num files in train partition: {len(train_list)}')
print(f'Num files in test partition: {len(test_list)}')
print(f'Num files in test_all partition: {len(test_all_list)}')
