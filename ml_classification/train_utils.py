from torchvision import transforms
from torch.utils.data import DataLoader
from torch import nn, optim
import torch
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
from tqdm.auto import tqdm as tqdm_auto
import copy
import sys
import os

from attn_plot import plot_attn
import torchvision.utils as utils

def step(x, y, model, loss_fn, optimizer, attention_flag=False):
    m = nn.Sigmoid()
    optimizer.zero_grad()
    y = y.squeeze()
    if attention_flag:
        y_hat, _, _ = model(x)
        y_hat = y_hat.squeeze()
    else:
        y_hat = model(x).squeeze()

    # loss_epoch = loss_fn(y, y_hat)
    loss_epoch = loss_fn(y_hat, y)
    loss_epoch.backward()
    optimizer.step()

    y_hat_0_1 = (m(y_hat) > 0.5)

    acc = accuracy_score(y.int().cpu().numpy(), y_hat_0_1.int().cpu().numpy())
    f1 = f1_score(y.int().cpu().numpy(), y_hat_0_1.int().cpu().numpy())
    rec = recall_score(y.int().cpu().numpy(), y_hat_0_1.int().cpu().numpy())
    return loss_epoch.detach().cpu(), acc, f1, rec

def train_loop(dataloader, model, loss_fn, optimizer, device, scheduler=None
               , attention_flag=False):
    model.train()
    # num_batches = len(dataloader)
    cnt = 0
    epoch_loss = 0
    acc_cum = 0
    f1_cum = 0
    rec_cum = 0

    for model_input, y, _, _, _ in dataloader:

        print("Batch train %d" % (cnt + 1))
        model_input = model_input.to(device)
        y = y.to(device)
        loss, acc, f1, rec = step(
            model_input, y, model, loss_fn, optimizer, attention_flag)

        epoch_loss += loss.item()
        acc_cum += acc
        f1_cum += f1
        rec_cum += rec
        cnt += 1
        # cos
        scheduler.step()
    avg_loss = epoch_loss / cnt
    acc_cum = acc_cum / cnt
    f1_cum = f1_cum / cnt
    rec_cum = rec_cum / cnt

    return avg_loss, acc_cum, f1_cum, rec_cum

def val_loop(dataloader, model, loss_fn, device
             , attention_flag=False):
    model.eval()
    # num_batches = len(dataloader)
    cnt = 0
    val_loss = 0
    acc_cum = 0
    f1_cum = 0
    rec_cum = 0
    m = nn.Sigmoid()
    with torch.no_grad():
        for model_input, y, _, _, _ in dataloader:
            print("Batch validation %d" % (cnt + 1))
            model_input = model_input.to(device)
            y = y.to(device).squeeze()
            if attention_flag:
                y_hat, _, _ = model(model_input)
                y_hat = y_hat.squeeze()
            else:
                y_hat = model(model_input).squeeze()

            # loss = loss_fn(y, y_hat)
            loss = loss_fn(y_hat, y)

            y_hat_0_1 = (m(y_hat) > 0.5)

            # print(y.shape)
            # print(y.int().cpu().numpy().shape)
            # print(y_hat_0_1.int().cpu().numpy().shape)


            acc = accuracy_score(y.int().cpu().numpy(), y_hat_0_1.int().cpu().numpy())
            f1 = f1_score(y.int().cpu().numpy(), y_hat_0_1.int().cpu().numpy())
            rec = recall_score(y.int().cpu().numpy(), y_hat_0_1.int().cpu().numpy())

            val_loss += loss.item()
            acc_cum += acc
            f1_cum += f1
            rec_cum += rec
            cnt += 1

    val_avg_loss = val_loss / cnt
    acc_cum = acc_cum / cnt
    f1_cum = f1_cum / cnt
    rec_cum = rec_cum / cnt
    return val_avg_loss, acc_cum, f1_cum, rec_cum

def test(model, dataloader, device, attention_flag=False):
    # test
    model.eval()
    predictions = []
    measurements = []
    state_name_list = []
    lat_list = []
    lon_list = []
    m = nn.Sigmoid()
    cnt = 0
    count_case = 0
    with torch.no_grad():
        for model_input, y, state_name, lat, lon in dataloader:
            print("Batch test %d" % (cnt + 1))
            cnt += 1
            model_input = model_input.to(device)
            y = y.to(device).squeeze()
            if attention_flag:
                y_hat, _, _ = model(model_input)
                y_hat = y_hat.squeeze()
            else:
                y_hat = model(model_input).squeeze()

            y_hat_0_1 = (m(y_hat) > 0.5)

            for i in range(len(y_hat)):
                measurements.append(y[i].int().cpu().numpy())
                predictions.append(y_hat_0_1[i].int().cpu().numpy())

                state_name_list.append(state_name[i])

                lat_list.append(lat[i].cpu().numpy())
                lon_list.append(lon[i].cpu().numpy())

                count_case += 1

    return measurements, predictions, count_case, state_name_list, lat_list, lon_list

# def test_attn(model, dataloader, device):
#     # test
#     model.eval()
#     predictions = []
#     measurements = []
#     attn = []
#     m = nn.Sigmoid()
#     cnt = 0
#     count_case = 0
#     with torch.no_grad():
#         for model_input, y, state_name, lat, lon in dataloader:
#             print("Batch test %d" % (cnt + 1))
#             cnt += 1
#             model_input = model_input.to(device)
#             y = y.to(device).squeeze()

#             y_hat, a1, a2 = model(model_input)
#             y_hat = y_hat.squeeze()

#             y_hat_0_1 = (m(y_hat) > 0.5)
#             test_dir_path = f"/attention_images/test_plot_{cnt}"
#             if not os.path.exists(test_dir_path):
#                 os.mkdir(test_dir_path)
#             for i in range(len(y_hat)):
#                 measurements.append(y[i].int().cpu().numpy())
#                 predictions.append(y_hat_0_1[i].int().cpu().numpy())
#                 attn.append([model_input[i], a1[i], a2[i]])

#                 # print(model_input.shape)
#                 ####
#                 I_test = utils.make_grid(model_input[0:8], nrow=8, normalize=True, scale_each=True)
#                 print(I_test.shape)
#                 plot_attn(attn_list=[I_test, a1[0:8], a2[0:8]], path_to_file=f'/attention_images/test_plot_{cnt}', num_plot = i)
#                 ###
#                 count_case += 1

#     return measurements, predictions, count_case, attn

def test_attn(model, dataloader, device, current_state_name, model_name):
    model.eval()
    predictions = []
    measurements = []
    attn = []
    m = nn.Sigmoid()
    cnt = 0
    count_case = 0

    base_path = "/path"
    with torch.no_grad():
        for model_input, y, state_name, lats, lons in dataloader:
            print("Batch test %d" % (cnt + 1))
            cnt += 1
            model_input = model_input.to(device)
            y = y.to(device).squeeze()
            y_hat, a1, a2 = model(model_input)
            print(f"Pool-3 Attention: Min={a1.min()}, Max={a1.max()}")
            print(f"Pool-4 Attention: Min={a2.min()}, Max={a2.max()}")
            y_hat = y_hat.squeeze()
            y_hat_0_1 = (m(y_hat) > 0.5)
            #test_dir_path = f"/attention_images/{current_state_name}/{model_name}/test_plot_{cnt}"
            test_dir_path = os.path.join(
                                        base_path,
                                        "attention_images",
                                        current_state_name,
                                        model_name,
                                        f"test_plot_{cnt}"
                                    )
            os.makedirs(test_dir_path, exist_ok=True)

            batch_size = model_input.size(0)
            for i in range(batch_size):
                measurements.append(y[i].int().cpu().numpy())
                predictions.append(y_hat_0_1[i].int().cpu().numpy())
                attn.append([model_input[i], a1[i], a2[i]])
                # Extract the state_name and ground_truth
                image_name = state_name[i]  # Assuming state_name is a list of strings
                ground_truth = y[i].item()  # Convert tensor to scalar
                # Plot attention maps for the current sample
                plot_attn(
                    attn_list=[model_input[i], a1[i], a2[i]],
                    path_to_file=test_dir_path,
                    num_plot=count_case,
                    image_name=image_name,
                    ground_truth=ground_truth,
                    lat=lats[i],
                    lon=lons[i]
                )
                count_case += 1
    return measurements, predictions, count_case, attn

def eval_confusion_matrix(y, y_hat):
    return confusion_matrix(y, y_hat)

def eval_metrics(y, y_hat):
    acc = accuracy_score(y, y_hat)
    pre = precision_score(y, y_hat)
    rec = recall_score(y, y_hat)
    f1 = f1_score(y, y_hat)

    return [acc, pre, rec, f1]
