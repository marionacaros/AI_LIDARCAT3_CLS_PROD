import os
import glob
import random
import json

# ----------------------------------------- DATASET BLOCKS PARTITION  -----------------------------------------------

path_dict = 'dicts'

# set variables
path="/dades/LIDAR/towers_detection/INFER_107EbreSelec_80x80_s10_p8k_f64"

o_path = 'train_test_files/infer_towersLv3_80x80/'
print(f'Output path: {o_path}')

if not os.path.exists(o_path):
    os.makedirs(o_path)

paths_pc = []

paths_pc = paths_pc + glob.glob(path + '/*pt')
print(f'Example train path: {paths_pc[-1]}')
print(f'Num files to infer: {len(paths_pc)}')


# ------------------------------------ create textfile from dicts with names of files --------------------------------
infer_file = open(o_path + 'infer_files.txt', 'w')

with open(path_dict + '/dataset_tiles_partition_LIDARCAT3towers.json', 'r') as f:
    tiles = json.load(f)

for file in paths_pc:
    infer_file.write( file + '\n')

infer_file.close()
