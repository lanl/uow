import os
import pickle
import torch
import numpy as np
from torch import optim
from tqdm import tqdm
from torch.nn import BCEWithLogitsLoss
import copy
from model1 import (get_resnet18, get_resnet50\
                    , get_cnn, get_resnet101, get_effnets\
                    , get_effnetm, get_regnet_y_400mf\
                    , get_mnasnet0_5, get_squeezenet1_1\
                    , get_vgg13_bn, get_regnet_y_400mf_Net_ph\
                    , get_vgg13_bn_attention\
                    , get_vgg16_bn_attention, get_effnetm)
from model2 import (get_mobilenet_v2_attention, get_resnet18_attention)

from train_utils import train_loop, val_loop, eval_metrics, test

def initialize_model(model_name, device, pretrained=True, freezing=False):
    if model_name == "vgg13_bn":
        return get_vgg13_bn(device, pretrained=pretrained, freeze_params=freezing, ph=False)
    elif model_name == "vgg16_bn_attention":
        return get_vgg16_bn_attention(device, pretrained=pretrained, freeze_params=False, ph=False, dropout=0.4)
    elif model_name == "regnet_y_400mf":
        return get_regnet_y_400mf(device, pretrained=pretrained, freeze_params=freezing, ph=False)
    elif model_name == "resnet50":
        return get_resnet50(device, pretrained=pretrained, freeze_params=freezing, ph=False)   
    elif model_name == "resnet101":
        return get_resnet101(device, pretrained=pretrained, freeze_params=freezing, ph=False)
    elif model_name == "vgg13_bn_attention":
        return get_vgg13_bn_attention(device, pretrained=pretrained, freeze_params=freezing, ph=False, dropout=0.3, preprocess_flag=False)
    elif model_name == "mobilenet_v2_attention":
        return get_mobilenet_v2_attention(device, pretrained=pretrained, freeze_params=freezing, ph=False, dropout=0.4, preprocess_flag=False)
    elif model_name == "resnet18":
        return get_resnet18(device, pretrained=pretrained, freeze_params=freezing)    
    elif model_name == "effnetm":
        return get_effnetm(device, pretrained=pretrained, freeze_params=freezing)
    elif model_name == "resnet18_attention":
        return get_resnet18_attention(device, pretrained=pretrained, freeze_params=freezing, ph=False, dropout=0.4, preprocess_flag=False)
    else:
        raise ValueError(f"Model {model_name} is not recognized.")




def prepare_optimizer_scheduler(model, lr, weight_decay, epochs, samples_train, batch_size_train):
    non_frozen_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(non_frozen_parameters, lr=lr, weight_decay=weight_decay)
    total_step = epochs * int(samples_train / batch_size_train + 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_step)
    return optimizer, scheduler

def initialize_loss_dict():
    return {'epochs': [], 'loss_hist': [], 'acc_hist': [], 'f1_hist': [], 'rec_hist': [],
            'val_loss_hist': [], 'val_acc_hist': [], 'val_f1_hist': [], 'val_rec_hist': []}

def train_and_validate(model, train_dataloader, val_dataloader, loss_fn, optimizer, scheduler, device, attention_flag, epochs, model_name, best_model_path, patience):
    min_val_loss = np.Inf
    loss_dict = initialize_loss_dict()
    no_improvement = 0 
    #best_model_path = os.path.join("/lustre/scratch5/akim/for_process_raw_data/for_running/state_", current_state_name,"_", model_name + "_best_state.pth")
    ####
    #if os.path.exists(best_model_path): 
    #    checkpoint = torch.load(best_model_path, map_location=torch.device(device))
    #    print(checkpoint.keys())
    #    model.load_state_dict(checkpoint['model_state_dict'])
    #    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #    loss_dict = checkpoint.get('loss_dict')  # Load or initialize
    #    min_val_loss = loss_dict.get('val_best_loss', min_val_loss)

        # if epoch checkpoints exists, load the last epoch
    #    if loss_dict.get('epochs') and len(loss_dict['epochs']) > 0:
    #        start_epoch = loss_dict['epochs'][-1] + 1
    #        print(f"checkpoint loaded successfully, starting at epoch {loss_dict['epochs'][-1]}")
    #        print(f"print loss_dict: {loss_dict}")
    #    else:
    #        start_epoch = 1  # or another default value, if needed
    #        print(f"no checkpoint found, starting at {start_epoch}")
    #else:
    #    print("No checkpoint found, starting from scratch.")
    #    print(loss_dict)
    ##
    
    for epoch in tqdm(range(1, epochs + 1), unit='epoch'):
        epoch_loss, epoch_acc, epoch_f1, epoch_rec = train_loop(train_dataloader, model,
                                                                loss_fn, optimizer, device, scheduler, attention_flag)
        val_loss, val_acc, val_f1, val_rec = val_loop(val_dataloader, model, loss_fn, device, attention_flag)

        loss_dict['epochs'].append(epoch)
        loss_dict['loss_hist'].append(epoch_loss)
        loss_dict['acc_hist'].append(epoch_acc)
        loss_dict['f1_hist'].append(epoch_f1)
        loss_dict['rec_hist'].append(epoch_rec)
        loss_dict['val_loss_hist'].append(val_loss)
        loss_dict['val_acc_hist'].append(val_acc)
        loss_dict['val_f1_hist'].append(val_f1)
        loss_dict['val_rec_hist'].append(val_rec)

        if min_val_loss > val_loss:
            min_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"[{epoch}] Validation loss improved: {val_loss:.10f}")
            #best_model = copy.deepcopy(model)
            #torch.save({
            #    'epoch': epoch,
            #    'model_state_dict': model.state_dict(),
            #    'optimizer_state_dict': optimizer.state_dict(),
            #    'scheduler_state_dict': scheduler.state_dict(),
            #    'val_best_loss': min_val_loss,
            #    'loss_dict': loss_dict
            #}, best_model_path)
        else:
            no_improvement += 1
            print(f"[Epoch {epoch}] No improvement. (Patience: {no_improvement}/{patience})")
            if no_improvement > patience:
                print("Early stopping triggered.")
                break

        torch.cuda.empty_cache()

    return loss_dict

def evaluate_model(model, dataloader, device, attention_flag):
    y, y_hat, _, state_name_list, lat_list, lon_list = test(model, dataloader, device, attention_flag)
    return {
        "y": y,
        "y_hat": y_hat,
        "state_name": state_name_list,
        "lat": lat_list,
        "lon": lon_list
    }

def save_evaluation_results(data_dict, metrics_dir, run, dataset_type):
    fname = f"{dataset_type}_data_dict_{run}.pkl"
    path_to_save_data_dict = os.path.join(metrics_dir, fname)
    with open(path_to_save_data_dict, 'wb') as fp:
        pickle.dump(data_dict, fp)
    print(f'{dataset_type} dictionary saved successfully to file')

def evaluate_and_save(model, dataloader, device, attention_flag, metrics_dir, run, dataset_type):
    data_dict = evaluate_model(model, dataloader, device, attention_flag)
    save_evaluation_results(data_dict, metrics_dir, run, dataset_type)
    return data_dict["y"], data_dict["y_hat"]

def log_performance(run, total_time, model, eval_metrics, y, y_hat, performances_list):
    eval_results = eval_metrics(y, y_hat)
    #performances_list.append([run, total_time, count_parameters(model)] + eval_results)
    count_pars = sum(p.numel() for p in model.parameters() if p.requires_grad)
    performances_list.append([run, total_time, count_pars] + eval_results)
    return performances_list

def load_best_model(model, model_name, best_model_path, device = 'cuda'):
    #best_model_path = os.path.join("/lustre/scratch5/akim/for_process_raw_data/for_running/state_", current_state_name,"_", model_name + "_best_state.pth")
    loaded_state = torch.load(best_model_path, map_location=device)
    model.load_state_dict(loaded_state)
    return model
