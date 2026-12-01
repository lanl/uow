from wds_dataloader import load_data
from utils import set_seed, create_dir, count_parameters

import os

import matplotlib.pyplot as plt
import time

from model1 import (get_resnet18, get_resnet50\
                    , get_cnn, get_resnet101, get_effnets\
                    , get_effnetm, get_regnet_y_400mf\
                    , get_mnasnet0_5, get_squeezenet1_1\
                    , get_vgg13_bn, get_regnet_y_400mf_Net_ph\
                    , get_vgg13_bn_attention\
                    , get_vgg16_bn_attention)

from train_utils import train_loop, val_loop, eval_metrics, test, test_attn

from training_utils import (
   initialize_model, prepare_optimizer_scheduler, train_and_validate, evaluate_and_save, log_performance, load_best_model
)

from plot_utils import convert_to_dataframe, save_performance_to_csv, save_loss_plots

import torch
from torch import nn, optim
from torch.nn.modules.loss import BCEWithLogitsLoss

import numpy as np
import pandas as pd
from tqdm import tqdm

import pickle
from attn_plot import visualize_attention, plot_attn

def main():
    pretrained = True
    freezing = True
    attention_flag = True
    sources = "LANL"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    batch_size_train = 32
    batch_size_val = 32
    batch_size_test = 32

    current_state_name = 'CA'
    model_name = "vgg13_bn_attention"
    base_path = "/path"
    state_folder = "state_checkpoints"
    subfolder = f"newstate_{current_state_name}"
    file_name = f"{model_name}_best_state_all.pth"
    state_path = os.path.join(base_path, state_folder)
    subfolder_path = os.path.join(state_path, subfolder)
    best_model_path = os.path.join(subfolder_path, file_name)
    data_path = "/balanced_dataset"

    model = initialize_model(model_name, device, pretrained=pretrained, freezing=freezing)
    model = load_best_model(model, model_name, best_model_path)
    model.eval()
    model.to(device)


    train_dataloader, val_dataloader, test_dataloader, samples_train \
    = load_data(batch_size_train, batch_size_val, batch_size_test, data_path, current_state_name)

    measurements, predictions, count_case, attn = test_attn(model, test_dataloader, device, current_state_name, model_name)
    print(attn)
    # I_train, labels = next(iter(train_dataloader)) 
    # I_train = I_train.to(device)
    # with torch.no_grad():
    #     output, a1, a2 = model(I_train)
    # plot_attn([I_train, a1, a2], path_to_file='/attention_images', num_plot='1')
    # print("Done!")



if __name__ == "__main__":
    main()
    
