import pathlib
import os
from os import walk
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import random


def count_files_with_endswith_tif(path_to_file, pos_neg_folders):
    count_dict = dict()
    for i, each_folder in enumerate(pos_neg_folders):
        c = 0
        path_use = os.path.join(path_to_file, each_folder)

        for path in pathlib.Path(path_use).iterdir():
            if path.is_file() and str(path).endswith(".tif"):
                c += 1
        count_dict[each_folder] = c

    return count_dict

def numpy2pil(np_array: np.ndarray) -> Image:

    assert_msg = 'Input shall be a HxWx3 ndarray'
    assert isinstance(np_array, np.ndarray), assert_msg
    assert len(np_array.shape) == 3, assert_msg
    assert np_array.shape[2] == 3, assert_msg

    img = Image.fromarray(np_array, 'RGB')
    return img

def list_of_file_endwith_tif(path_to_file, pos_neg_folders):

    path_use = os.path.join(path_to_file, pos_neg_folders)
    res = []
    for file in os.listdir(path_use):
        if file.endswith('.tif'):
            res.append(file)

    return res


def list_of_file_endwith_png(path_to_file):
    path_use = os.path.join(path_to_file)
    res = []
    for file in os.listdir(path_use):
        if file.endswith('.png'):
            res.append(file)

    return res

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

def create_dir(dir_path):
    if os.path.exists(dir_path):
        return 0
    else:
        os.makedirs(dir_path)
        print("Created directory at:", dir_path)
        return 1

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
