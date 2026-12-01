from wds_dataloader import load_data, load_data_for_testing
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
import argparse

import pickle
from attn_plot import visualize_attention, plot_attn
from sklearn.metrics import confusion_matrix, roc_curve, auc


def main(current_state_name, model_name, case):
    pretrained = True
    freezing = True
    attention_flag = True
    #case = 'unbalanced'

    sources = "LANL"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    batch_size_train = 32
    batch_size_val = 32
    batch_size_test = 32

    #current_state_name = 'NM'
    #model_name = "vgg13_bn_attention"
    base_path = "/path"
    state_folder = f"state_checkpoints_{case}"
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


    #train_dataloader, val_dataloader, test_dataloader, samples_train \
    #= load_data(batch_size_train, batch_size_val, batch_size_test, data_path, current_state_name)
    test_dataloader = load_data_for_testing(batch_size_test, data_path, current_state_name)
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels, _, _, _ in test_dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if isinstance(outputs, list) or isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = torch.sigmoid(outputs.squeeze())
            #probs = torch.sigmoid(outputs.squeeze())
            preds = (probs > 0.5).int()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())



    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)

    df_cm = pd.DataFrame(cm,
                         index=["Actual Negative", "Actual Positive"],
                         columns=["Predicted Negative", "Predicted Positive"])

    #save the Confusion Matrix to fiel
    df_cm.to_csv(f"/path/results_{case}/confusion_matrix_{current_state_name}_{model_name}.csv")

    print("Confusion matrix saved to 'confusion_matrix.csv'")

    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    print("AUC:", roc_auc)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(f"/path/results_{case}/roc_{current_state_name}_{model_name}.eps", format="eps")  
    plt.savefig(f"/path/results_{case}/roc_{current_state_name}_{model_name}.png", format="png") 


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate confusion matrix for a given model and state.")
    
    parser.add_argument("--current_state_name", type=str, default="NM",
                        help="Name of the current state (default: 'NM')")
    parser.add_argument("--model_name", type=str, default="vgg13_bn_attention",
                        help="Name of the model to use (default: 'vgg13_bn_attention')")
    parser.add_argument("--case", type=str, default="unbalanced",
                        help="Name of the case to use (default: 'unbalanced')")
        
    args = parser.parse_args()
    
    main(args.current_state_name, args.model_name, args.case)
    

