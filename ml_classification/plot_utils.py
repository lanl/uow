import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def convert_to_dataframe(performances, columns):
    return pd.DataFrame(performances, columns=columns)

def save_performance_to_csv(df, metrics_dir, filename):
    filepath = os.path.join(metrics_dir, filename)
    df.to_csv(filepath, index=False)
    print(f"Saved performance metrics to {filepath}")

def save_loss_plots(loss_dict, result_dir, run):
    loss_dir = os.path.join(result_dir, "loss_history")
    create_dir(loss_dir)

    # Save loss dictionary
    d_fname = f"loss_dict_{run}.npy"
    d_path = os.path.join(loss_dir, d_fname)
    np.save(d_path, loss_dict)

    # List of metrics to plot
    metrics = [
        ('f1_hist', 'val_f1_hist', 'F1', 'loss_curves_f1_%s.png'),
        ('rec_hist', 'val_rec_hist', 'Recall', 'loss_curves_rec_%s.png'),
        ('acc_hist', 'val_acc_hist', 'ACC', 'loss_curves_acc_%s.png'),
        ('loss_hist', 'val_loss_hist', 'BCE', 'loss_curves_%s.png')
    ]

    # Iterate through metrics and generate plots
    for train_metric, val_metric, ylabel, fname_template in metrics:
        plt.clf()
        plt.plot(loss_dict['epochs'], loss_dict[train_metric], label='Training')
        plt.plot(loss_dict['epochs'], loss_dict[val_metric], label='Validation')
        plt.title("Loss Curves During Training")
        plt.legend()
        plt.xlabel("Epoch")
        plt.ylabel(f"Loss ({ylabel})")
        fname = fname_template % run
        fig_save_path = os.path.join(loss_dir, fname)
        plt.savefig(fig_save_path)
        print(f"Saved figure to: {fig_save_path}")

    print(f"Saved loss history to: {d_path}")

def create_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
