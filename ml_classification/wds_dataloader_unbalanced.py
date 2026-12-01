from PIL import Image
from torchvision.transforms import ToTensor, ToPILImage
from torch.utils.data import IterableDataset
from torchvision import transforms
import numpy as np
import random
import tarfile
import io
import os
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch
import webdataset as wds
from itertools import islice
from tqdm.auto import tqdm
import tarfile
import subprocess

def identity(x):
    return x

def str_to_num(x):
    return torch.from_numpy(np.array(np.float32(x)))

#changed json names
def preprocess_json(sample):
    image, json = sample
    #print(json)
    try:
        ground_truth = json["ground_truth"]
        ground_truth = torch.from_numpy(np.array(np.float32(ground_truth)))
        state_name = json["stateId"]
        lat = json["latitude"]
        lon = json["longitude"]
    except:
        print('something is wrong')
    return image, ground_truth, state_name, lat, lon



#normalize each RGB channel for our data; get this from train data
def get_mean_std(dataset, batch_size):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mean = 0.
    std = 0.
    total_images_count = 0
    for images, _ in dataloader:
        batch_samples = images.size(0)  
        images = images.view(batch_samples, images.size(1), -1)  # reshape to (batch, channels, pixels)
        mean += images.mean(2).sum(0)  
        std += images.std(2).sum(0)    # sum up std across batch
        total_images_count += batch_samples
    mean /= total_images_count
    std /= total_images_count
    return mean, std




def load_data_for_test(path_to_file):
    dataset = (
    wds.WebDataset(path_to_file)
    .decode("pil")
    .to_tuple("png", "json")
    .map_tuple(preproc, identity)
    )

    dataset = dataset.map(preprocess_json)

    return dataset

import logging

logging.basicConfig(level=logging.INFO)


def log_keys(sample):
    print(f"Available keys: {list(sample.keys())}")
    return sample

def load_data_for_each_set(path_to_file, mean, std, batch_size):
    buffer_size = 5000 #doesnt matter if num of images are less in tar file
    normalize = transforms.Normalize(mean=mean.tolist(), std=std.tolist())
    
    preproc = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    dataset = (
        wds.WebDataset(path_to_file)
        .shuffle(buffer_size, initial=buffer_size)
        .decode("pil")
        .to_tuple("png", "json")
        .map_tuple(preproc, identity)
        .map(preprocess_json) #changed, added
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True) #added

    #dataset = dataset.map(preprocess_json) #commented

    return dataloader#dataset

#changed names of tar.gz AK, added functios to get mean/std
#tar --sort=name -cf test.tar test/
def get_training_mean_std(path_to_file, batch_size):
    dataset = (
        wds.WebDataset(path_to_file, shardshuffle=False)
        .decode("pil")
        .to_tuple("png", "json")
        )
    dataset_for_stats = dataset.map_tuple(transforms.ToTensor(), identity)  # Convert to tensor for stats calculation
    mean, std = get_mean_std(dataset_for_stats, batch_size)
    return mean, std 


def archive_folder(folder_path, archive_name):
    tar_name = os.path.join("../dataset/", archive_name) #change path where to archive
    with tarfile.open(tar_name, 'w:gz') as tar:
        tar.add(folder_path)
    print(f"Archived folder {folder_path} to {tar_name}")

def load_data(batch_size_train, batch_size_val, batch_size_test, data_path, state_name):
    #archive_folder("../dataset/uw_train_samples_TX", "uw_train_samples_TX.tar.gz") 
    #archive_folder("../dataset/uw_val_samples_TX", "uw_val_samples_TX.tar.gz") 
    #archive_folder("../dataset/uw_test_samples_TX", "uw_test_samples_TX.tar.gz")
    #print("archived") 
    #'/usr/projects/t23_ad6800/shared/for_process_raw_data/balanced_dataset/TX_train.tar.gz'
    train_tar_file_path = f"{data_path}/{state_name}_train.tar.gz"
    mean, std = get_training_mean_std(train_tar_file_path, batch_size_train)
    print(f"mean {mean}")
    print(f"std {std}")
    result = subprocess.run(f"tar -tf {train_tar_file_path} | wc -l", shell=True, capture_output=True, text=True)
    num_files = int(result.stdout.strip())
    num_samples = num_files // 2
    print(f"num_samples {num_samples}")
    
    train_dataloader = load_data_for_each_set(train_tar_file_path, mean, std, batch_size_train)
    #train_set = load_data_for_each_set(train_tar_file_path, mean, std)
    #train_dataloader = DataLoader(train_set.batched(batch_size_train), batch_size=None)
    #train_dataloader = DataLoader(train_set.batched(batch_size_train), drop_last = True)
    print("train dataloader completed")

    val_dataloader = load_data_for_each_set(f"{data_path}/{state_name}_val.tar.gz", mean, std, batch_size_val)
    #val_set = load_data_for_each_set(f"{data_path}/{state_name}_val.tar.gz", mean, std)
    #val_dataloader = DataLoader(val_set.batched(batch_size_val), batch_size=None)
    #val_dataloader = DataLoader(val_set.batched(batch_size_val), drop_last = True)
    print("val dataloader completed")
    
    test_dataloader = load_data_for_each_set(f"{data_path}/{state_name}_test.tar.gz", mean, std, batch_size_test)
    #test_set = load_data_for_each_set(f"{data_path}/{state_name}_test.tar.gz", mean, std)
    #test_dataloader = DataLoader(test_set.batched(batch_size_test), drop_last = True)
    #test_dataloader = DataLoader(test_set.batched(batch_size_test), batch_size=None)
    print("test dataloader completed")
    
    return train_dataloader, val_dataloader, test_dataloader, num_samples

def load_data_for_testing(batch_size_test, data_path, state_name):
    batch_size_train = batch_size_test
    #test_set = load_data_for_test('uw_test_samples_TX.tar.gz', mean, std)
    mean, std = get_training_mean_std(f"{data_path}/{state_name}_train.tar.gz", batch_size_train)
    test_set = load_data_for_each_set(f"{data_path}/{state_name}_test.tar.gz", mean, std, batch_size_test)
    #test_dataloader = DataLoader(test_set.batched(batch_size_test), batch_size=None, shuffle=False)
    return test_set