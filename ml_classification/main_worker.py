from wds_dataloader import load_data
from utils import set_seed, create_dir, count_parameters

import os
import argparse

import matplotlib.pyplot as plt
import time
import random
from model1 import (get_resnet18, get_resnet50\
                    , get_cnn, get_resnet101, get_effnets\
                    , get_effnetm, get_regnet_y_400mf\
                    , get_mnasnet0_5, get_squeezenet1_1\
                    , get_vgg13_bn, get_regnet_y_400mf_Net_ph\
                    , get_vgg13_bn_attention\
                    , get_vgg16_bn_attention)
from model2 import (get_mobilenet_v2_attention, get_resnet18_attention)

from train_utils import train_loop, val_loop, eval_metrics, test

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
import torch.nn.functional as F
import uuid
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )

        #pt = torch.exp(-bce_loss)
        #focal_loss = self.alpha * ((1 - pt) ** self.gamma) * bce_loss
        pt = torch.exp(-bce_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * ((1 - pt) ** self.gamma) * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def main():
    RANDOM_SEED = 2024
    random.seed(RANDOM_SEED) 
    parser = argparse.ArgumentParser(description='Training Script for Model')

    parser.add_argument(
        '--current_state_name',
        type=str,
        default='TX',
        help='Name of the current state (default: TX)'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default='vgg13_bn_attention',
        help='Name of the model to use (default: vgg13_bn_attention)'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.25,
        help='Alpha parameter for FocalLoss (default: 0.25)'
    )
    parser.add_argument(
        '--gamma',
        type=float,
        default=2.0,
        help='Gamma parameter for FocalLoss (default: 2.0)'
    )

    # Parse the arguments
    args = parser.parse_args()

    # Assign parsed arguments to variables
    current_state_name = args.current_state_name
    model_name = args.model_name
    alpha = args.alpha
    gamma = args.gamma

    print(f"Current State Name: {current_state_name}")
    print(f"Model Name: {model_name}")
    print(f"FocalLoss Alpha: {alpha}")
    print(f"FocalLoss Gamma: {gamma}")

    '''
    number of runs -> it would train the model runs times.
    '''
    runs = 3
    epochs = 100 
    patience = 20
    model_name = model_name#"regnet_y_400mf"#vgg13_bn_attention"#"resnet18_attention"#"vgg13_bn_attention"#"resnet18_attention"#"mobilenet_v2_attention"#"vgg13_bn_attention" 

    pretrained = True
    freezing = True
    attention_flag = True

    batch_size_train = 32
    batch_size_val = 32
    batch_size_test = 32

    # split_save_dir = os.path.join("/path/", current_state_name)
    # os.makedirs(split_save_dir, exist_ok=True)
    # os.makedirs(os.path.join(split_save_dir, "train"), exist_ok=True)
    # os.makedirs(os.path.join(split_save_dir, "test"), exist_ok=True)
    # os.makedirs(os.path.join(split_save_dir, "val"), exist_ok=True)

    sources = "LANL"
    #experiment_name = "%s-%s" % (model_name, sources)
    result_dir = "/path/model_metrics/" + current_state_name + "/" + model_name 
    create_dir(result_dir)

    metrics_dir = os.path.join(result_dir, "metrics")
    create_dir(metrics_dir)
    base_path = "/path"
    state_folder = "state_checkpoints"
    subfolder = f"newstate_{current_state_name}"
    file_name = f"{model_name}_best_state_all.pth"

    state_path = os.path.join(base_path, state_folder)
    subfolder_path = os.path.join(state_path, subfolder)
    best_model_path = os.path.join(subfolder_path, file_name)

    data_path = "/dataset"

    os.makedirs(subfolder_path, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    print("Device:", device)

    '''
    from scratch
    pretrained = False
    freezing = False
    attention_flag = False

    finetuning
    pretrained = True
    freezing = True
    attention_flag = False
    '''

    #best_model_path = os.path.join("/path/newstate_", current_state_name,"/_", model_name + "_best_state_all.pth")


    if pretrained:
        if freezing:
            lr = 0.0001
        else:
            lr = 0.0001
    else:
        lr = 0.001

    train_dataloader, val_dataloader, test_dataloader, samples_train \
    = load_data(batch_size_train, batch_size_val, batch_size_test, data_path, current_state_name)
    print(f"Number of trained samples: {samples_train}")
    performances_test = []
    performances_val = []
    performances_train = []

    for run in range(1, runs + 1):

        print(f"Run {run}/{runs}")
        set_seed(run)
        tic = time.time()

        # Initialize model, optimizer, scheduler, and loss function
        model = initialize_model(model_name, device, pretrained=pretrained, freezing=freezing)
        optimizer, scheduler = prepare_optimizer_scheduler(model, lr, weight_decay=5e-2, epochs=epochs, samples_train=samples_train, batch_size_train=batch_size_train)
        #loss_fn = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean') #BCEWithLogitsLoss()
        
        loss_fn = BCEWithLogitsLoss()


        # Checkpoint loading
        #start_epoch = 0
        #min_val_loss = float('inf')
        #if os.path.exists(best_model_path):
        #    checkpoint = torch.load(best_model_path, map_location=torch.device('cpu'))
        #    print("Checkpoint Keys:", checkpoint.keys())
        #    print("Model State Keys:", checkpoint['model_state_dict'].keys())
        #    model_keys = set(model.state_dict().keys())
        #    checkpoint_keys = set(checkpoint['model_state_dict'].keys())

        #    missing_keys = model_keys - checkpoint_keys
        #    unexpected_keys = checkpoint_keys - model_keys

        #    print("Missing keys:", missing_keys)
        #    print("Unexpected keys:", unexpected_keys)
        #    model.load_state_dict(checkpoint['model_state_dict'])
        #    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        #    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        #    start_epoch = checkpoint['epoch'] + 1
        #    min_val_loss = checkpoint['val_best_loss']
        #    print(f"Resuming from checkpoint at epoch {start_epoch}, best val loss: {min_val_loss:.10f}")
        loss_dict = train_and_validate(model, train_dataloader, val_dataloader, loss_fn, optimizer, scheduler, device, attention_flag, epochs, model_name, best_model_path, patience)

        # Record the total training time
        toc = time.time()
        total_time = int((toc - tic) / 60)
        print(f"Total training time: {total_time} min", flush=True)

        # Load the best model for evaluation
        model = load_best_model(model, model_name, best_model_path, device)

        # Evaluate and save results for test, validation, and training sets
        test_y, test_y_hat = evaluate_and_save(model, test_dataloader, device, attention_flag, metrics_dir, run, "test")
        val_y, val_y_hat = evaluate_and_save(model, val_dataloader, device, attention_flag, metrics_dir, run, "val")
        train_y, train_y_hat = evaluate_and_save(model, train_dataloader, device, attention_flag, metrics_dir, run, "train")

        # Log performance
        performances_test = log_performance(run, total_time, model, eval_metrics, test_y, test_y_hat, performances_test)
        performances_val = log_performance(run, total_time, model, eval_metrics, val_y, val_y_hat, performances_val)
        performances_train = log_performance(run, total_time, model, eval_metrics, train_y, train_y_hat, performances_train)


        save_loss_plots(loss_dict, result_dir, run)


    columns = ["run", "training time", "num_params", "accuracy", "precision", "recall", "f1"]

    # Convert the performances lists to DataFrames
    performances_val_df = convert_to_dataframe(performances_val, columns)
    performances_test_df = convert_to_dataframe(performances_test, columns)
    performances_train_df = convert_to_dataframe(performances_train, columns)

    # Save the DataFrames to CSV files
    save_performance_to_csv(performances_val_df, metrics_dir, "val_metrics.csv")
    save_performance_to_csv(performances_test_df, metrics_dir, "test_metrics.csv")
    save_performance_to_csv(performances_train_df, metrics_dir, "train_metrics.csv")

    print("Saved metrics to dir:", metrics_dir)
    print("Done!")


#def run_test():
#    measurements, predictions, count_case, state_name_list, lat_list, lon_list = test(model, dataloader, device, attention_flag=False)

if __name__ == "__main__":
    main()
    
