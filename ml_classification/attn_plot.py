import os
import matplotlib.pyplot as plt
import time
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2


import torchvision.utils as utils


import torch.nn.functional as F


# def visualize_attention(I_train, a, up_factor=2, no_attention=False):
#     img = I_train.permute((1,2,0)).cpu().numpy()
#     # compute the heatmap
#     if up_factor > 1:
#         a = F.interpolate(a, scale_factor=up_factor, mode='bilinear', align_corners=False)
       
#     attn = utils.make_grid(a, nrow=8, normalize=True, scale_each=True)
#     attn = attn.permute((1,2,0)).mul(255).byte().cpu().numpy()
#     attn = cv2.applyColorMap(attn, cv2.COLORMAP_JET)
#     attn = cv2.cvtColor(attn, cv2.COLOR_BGR2RGB)
#     attn = np.float32(attn) / 255
#     # add the heatmap to the image
#     img = cv2.resize(img, (attn.shape[1], attn.shape[0]))

#     if no_attention:
#         return torch.from_numpy(img)
#     else:
#         vis = 0.6 * img + 0.4 * attn
#         return torch.from_numpy(vis)
def visualize_attention(I_train, a, up_factor=2, no_attention=False):#, amplify = 1):
    if I_train.is_sparse:
        I_train = I_train.to_dense()
    if I_train.dim() == 4:
        I_train = I_train.squeeze(0)
    elif I_train.dim() != 3:
        raise ValueError(f"Unexpected shape of I_train: {I_train.shape}")
    img = I_train.permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min() + 1e-5)  # Normalize image

    if a.is_sparse:
        a = a.to_dense()
    if a.dim() == 2:
        a = a.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, H, W)
    elif a.dim() == 3:
        a = a.unsqueeze(0)  # Shape: (1, C, H, W)
    else:
        raise ValueError(f"Unexpected shape of attention map a: {a.shape}")

    if up_factor > 1:
        a = F.interpolate(a, scale_factor=up_factor, mode='bilinear', align_corners=False)
    a = a.squeeze(0)  # Shape: (C, H_new, W_new)

    if a.shape[0] == 1:
        attn = a.squeeze(0).cpu().numpy()  # Shape: (H_new, W_new)
    else:
        attn = a.mean(0).cpu().numpy()
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-5)  # Normalize attention
    #attn = attn ** amplify #this is to highlight pool3
    attn = np.uint8(attn * 255)
    attn = cv2.applyColorMap(attn, cv2.COLORMAP_JET)
    attn = cv2.cvtColor(attn, cv2.COLOR_BGR2RGB)
    attn = np.float32(attn) / 255

    img = cv2.resize(img, (attn.shape[1], attn.shape[0]))
    if no_attention:
        return torch.from_numpy(img).permute(2, 0, 1)
    else:
        vis = 0.6 * img + 0.4 * attn
        return torch.from_numpy(vis).permute(2, 0, 1)

# def plot_attn(attn_list, path_to_file, num_plot):
#     I_train, a1, a2 = attn_list
#     I_train = utils.make_grid(I_train, nrow=8, normalize=True, scale_each=True)
#     print(I_train.shape, a1.shape, a2.shape)
#     # quit()
#     orig=visualize_attention(I_train, a1, up_factor=2, no_attention=True)
#     first=visualize_attention(I_train, a1, up_factor=2, no_attention=False)
#     second=visualize_attention(I_train, a2, up_factor=4, no_attention=False)


#     fig, (ax1, ax2,ax3) = plt.subplots(3, 1, figsize=(10, 10))
#     ax1.imshow(orig)
#     ax2.imshow(first)
#     ax3.imshow(second)
#     ax1.title.set_text('Input Images')
#     ax2.title.set_text('pool-3 attention')
#     ax3.title.set_text('pool-4 attention')
#     ax1.axis('off')
#     ax2.axis('off')
#     ax3.axis('off')
#     filename = os.path.join(path_to_file, str(num_plot) + ".png")

#     plt.savefig(filename)
#     # quit()
#     return
def plot_attn(attn_list, path_to_file, num_plot, image_name=None, ground_truth=None, lat=None, lon=None):
    I_train, a1, a2 = attn_list
    if I_train.is_sparse:
        I_train = I_train.to_dense()
    orig = visualize_attention(I_train, a1, up_factor=2, no_attention=True)#, amplify=1.0)
    first = visualize_attention(I_train, a1, up_factor=2, no_attention=False)#, amplify=2.0)
    second = visualize_attention(I_train, a2, up_factor=4, no_attention=False)#, amplify=1.0)

    orig = orig.permute(1, 2, 0).cpu().numpy()
    first = first.permute(1, 2, 0).cpu().numpy()
    second = second.permute(1, 2, 0).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    ax1, ax2, ax3 = axes
    ax1.imshow(orig)
    ax2.imshow(first)
    ax3.imshow(second)
    ax1.set_title('Input Image')
    ax2.set_title('Pool-3 Attention')
    ax3.set_title('Pool-4 Attention')
    ax1.axis('off')
    ax2.axis('off')
    ax3.axis('off')

    #if image_name and ground_truth is not None:
    #    annotation_text = f"State: {image_name}\nGround Truth: {ground_truth}\nLat: {lat}\nLon: {lon}"
    #    fig.text(0.5, 0.01, annotation_text, ha='center', fontsize=11)
    filename = os.path.join(path_to_file, f"{num_plot}_{image_name}.png")
    plt.savefig(filename, bbox_inches='tight')
    plt.close(fig)
