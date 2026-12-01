import os
import random
import tarfile
import subprocess
import numpy as np
import torch
import webdataset as wds
import uuid
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from itertools import islice
from tqdm.auto import tqdm

RANDOM_SEED = 2024
random.seed(RANDOM_SEED)

def identity(x):
    return x

def str_to_num(x):
    return torch.from_numpy(np.array(np.float32(x)))

def preprocess_json(sample):
    if not isinstance(sample, (list, tuple)) or len(sample) < 2:
        print("Unexpected sample format:", sample)
        return None, torch.tensor(-1.0), None, None, None
    
    image, json_data = sample
    try:
        ground_truth = float(json_data["ground_truth"])
        ground_truth = torch.tensor(ground_truth, dtype=torch.float32)
        state_name = json_data["stateId"]
        lat = json_data["latitude"]
        lon = json_data["longitude"]
    except Exception as e:
        print("Error in preprocess_json:", e)
        # Return placeholders so it's still a 5-tuple
        return image, torch.tensor(-1.0), None, None, None

    return image, ground_truth, state_name, lat, lon

def filter_balanced(sample, p_pos, p_neg):

    if sample is None or len(sample) < 5:
        return False

    _, ground_truth, _, _, _ = sample
    label = 1 if ground_truth.item() > 0.5 else 0

    if label == 1:
        return (random.random() < p_pos)
    else:
        return (random.random() < p_neg)

def compute_label_stats(path_to_file):

    pos_count = 0
    neg_count = 0

    dataset = (
        wds.WebDataset(path_to_file, shardshuffle=False)
        .decode("pil")
        .to_tuple("png", "json")
    )

    for sample in dataset:
        if not isinstance(sample, (list, tuple)) or len(sample) < 2:
            continue
        _, json_data = sample
        try:
            label = float(json_data["ground_truth"])
        except:
            label = 0.0  # default to negative if missing

        if label > 0.5:
            pos_count += 1
        else:
            neg_count += 1

    return pos_count, neg_count

def compute_keep_prob(pos_count, neg_count):
    """
    Returns p_pos, p_neg such that applying them in filter_balanced
    keeps about the same number of positives and negatives.
    """
    if pos_count == 0 or neg_count == 0:
        # Edge case: if one class is 0, just keep everything to avoid division by zero
        return 1.0, 1.0

    p_pos = 1.0
    p_neg = 1.0
    if pos_count > neg_count:
        # More positives than negatives => keep fewer positives
        p_pos = neg_count / float(pos_count)
    elif neg_count > pos_count:
        # More negatives than positives => keep fewer negatives
        p_neg = pos_count / float(neg_count)
    return p_pos, p_neg

def get_mean_std(dataset, batch_size):

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mean = 0.0
    std = 0.0
    total_images_count = 0

    for images, _ in dataloader:
        batch_samples = images.size(0)
        # Reshape to (batch, channels, width*height)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images_count += batch_samples

    mean /= total_images_count
    std /= total_images_count
    return mean, std


def save_subset_to_folder(sample, output_dir, set_name="train"):
    """
    Save the image in `sample` to `output_dir`, 
    naming it differently depending on whether it's positive or negative.
    Return the sample unchanged so pipeline can continue.
    """
    # sample is (image_tensor, ground_truth, state_name, lat, lon)
    if len(sample) < 5:
        return sample  # or raise an error

    image_tensor, ground_truth, state_name, lat, lon = sample

    # Convert the tensor to a PIL image if needed
    # If .map(preprocess_json) yields a PIL Image directly, skip this step
    if isinstance(image_tensor, torch.Tensor):
        # It's a tensor with shape (channels, H, W). Convert to PIL:
        pil_img = transforms.ToPILImage()(image_tensor)
    elif isinstance(image_tensor, Image.Image):
        # Already a PIL image
        pil_img = image_tensor
    else:
        print("[WARNING] Unknown image type:", type(image_tensor))
        return sample

    # Decide filename prefix based on label
    label_value = ground_truth.item()
    label_str = "pos" if label_value > 0.5 else "neg"

    # Generate unique filename
    filename = f"{set_name}_{label_str}_{uuid.uuid4().hex}.jpg"

    # Full path
    save_path = os.path.join(output_dir, filename)
    pil_img.save(save_path)

    return sample  # important: return sample so the pipeline continues properly


def load_data_for_each_set(path_to_file, mean, std, p_pos=None, p_neg=None, output_folder=None):

    buffer_size = 5000  # shuffle buffer
    normalize = transforms.Normalize(mean=mean.tolist(), std=std.tolist())

    preproc = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    local_rng = random.Random(RANDOM_SEED)

    dataset = (
        wds.WebDataset(path_to_file)
        .shuffle(buffer_size, initial=buffer_size, rng=local_rng)
        .decode("pil")
        .to_tuple("png", "json")
        .map_tuple(preproc, identity)
        .map(preprocess_json)  # => (image_tensor, ground_truth, state, lat, lon)
    )

    # Only filter if p_pos and p_neg are not None
    if p_pos is not None and p_neg is not None:
        dataset = dataset.select(lambda sample: filter_balanced(sample, p_pos, p_neg))

    return dataset

def get_training_mean_std(path_to_file, batch_size):

    dataset = (
        wds.WebDataset(path_to_file, shardshuffle=False)
        .decode("pil")
        .to_tuple("png", "json")
        .map_tuple(transforms.ToTensor(), identity)
    )
    mean, std = get_mean_std(dataset, batch_size)
    return mean, std

def load_data(batch_size_train, batch_size_val, batch_size_test, data_path, state_name):
    train_tar_file_path = f"{data_path}/{state_name}_train.tar.gz"
    mean, std = get_training_mean_std(train_tar_file_path, batch_size_train)
    print(f"[INFO] mean={mean}, std={std}")

    pos_count_train, neg_count_train = compute_label_stats(train_tar_file_path)
    p_pos_train, p_neg_train = compute_keep_prob(pos_count_train, neg_count_train)
    print(f"[TRAIN] pos_count={pos_count_train}, neg_count={neg_count_train}, p_pos={p_pos_train:.3f}, p_neg={p_neg_train:.3f}")

    val_tar_file_path = f"{data_path}/{state_name}_val.tar.gz"
    pos_count_val, neg_count_val = compute_label_stats(val_tar_file_path)
    p_pos_val, p_neg_val = compute_keep_prob(pos_count_val, neg_count_val)
    print(f"[VAL]   pos_count={pos_count_val}, neg_count={neg_count_val}, p_pos={p_pos_val:.3f}, p_neg={p_neg_val:.3f}")

    test_tar_file_path = f"{data_path}/{state_name}_test.tar.gz"
    pos_count_test, neg_count_test = compute_label_stats(test_tar_file_path)
    p_pos_test, p_neg_test = compute_keep_prob(pos_count_test, neg_count_test)
    print(f"[TEST]  pos_count={pos_count_test}, neg_count={neg_count_test}, p_pos={p_pos_test:.3f}, p_neg={p_neg_test:.3f}")


    train_dataset = load_data_for_each_set(
        path_to_file=train_tar_file_path,
        mean=mean,
        std=std,
        p_pos=p_pos_train,
        p_neg=p_neg_train
        #output_folder = os.path.join(save_dir, "train")
    )
    train_dataloader = DataLoader(train_dataset.batched(batch_size_train, partial=False), batch_size=None)

    val_dataset = load_data_for_each_set(
        path_to_file=val_tar_file_path,
        mean=mean,
        std=std,
        p_pos=p_pos_val,
        p_neg=p_neg_val
        #output_folder = os.path.join(save_dir, "val")
    )
    val_dataloader = DataLoader(val_dataset.batched(batch_size_val, partial=False), batch_size=None)

    test_dataset = load_data_for_each_set(
        path_to_file=test_tar_file_path,
        mean=mean,
        std=std,
        p_pos=p_pos_test,
        p_neg=p_neg_test
        #output_folder = os.path.join(save_dir, "test")
    )
    test_dataloader = DataLoader(test_dataset.batched(batch_size_test, partial=False), batch_size=None)

    result = subprocess.run(f"tar -tf {train_tar_file_path} | wc -l",
                            shell=True,
                            capture_output=True,
                            text=True)
    num_files = int(result.stdout.strip())
    num_samples = num_files // 2  # each sample is (image + json)

    print("[INFO] Data loaders ready.")
    return train_dataloader, val_dataloader, test_dataloader, num_samples

def load_data_for_testing(batch_size_test, data_path, state_name):
    train_tar_file_path = f"{data_path}/{state_name}_train.tar.gz"
    mean, std = get_training_mean_std(train_tar_file_path, batch_size_test)

    test_tar_file_path = f"{data_path}/{state_name}_test.tar.gz"
    pos_count_test, neg_count_test = compute_label_stats(test_tar_file_path)
    p_pos_test, p_neg_test = compute_keep_prob(pos_count_test, neg_count_test)

    test_dataset = load_data_for_each_set(
        path_to_file=test_tar_file_path,
        mean=mean,
        std=std,
        p_pos=p_pos_test,
        p_neg=p_neg_test
    )

    test_dataloader = DataLoader(test_dataset.batched(batch_size_test, partial=False),
                                 batch_size=None,
                                 shuffle=False)

    return test_dataloader

# def load_data_for_testing(batch_size_test, data_path, state_name):
#     batch_size_train = batch_size_test
#     #test_set = load_data_for_test('uw_test_samples_TX.tar.gz', mean, std)
#     mean, std = get_training_mean_std(f"{data_path}/{state_name}_train.tar.gz", batch_size_train)
#     test_set = load_data_for_each_set(f"{data_path}/{state_name}_test.tar.gz", mean, std, batch_size_test)
#     #test_dataloader = DataLoader(test_set.batched(batch_size_test), batch_size=None, shuffle=False)
#     return test_set