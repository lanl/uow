from torchvision import datasets, models, transforms
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.autograd import Variable
from utils import (count_parameters)
import os

# class AttentionBlock(nn.Module):
#     def __init__(self, in_features_l, in_features_g, attn_features, up_factor, normalize_attn=True):
#         super(AttentionBlock, self).__init__()
#         self.up_factor = up_factor
#         self.normalize_attn = normalize_attn
#         self.W_l = nn.Conv2d(in_channels=in_features_l, out_channels=attn_features, kernel_size=1, padding=0, bias=False)
#         self.W_g = nn.Conv2d(in_channels=in_features_g, out_channels=attn_features, kernel_size=1, padding=0, bias=False)
#         self.phi = nn.Conv2d(in_channels=attn_features, out_channels=1, kernel_size=1, padding=0, bias=True)
#     def forward(self, l, g):
#         N, C, W, H = l.size()
#         l_ = self.W_l(l)
#         g_ = self.W_g(g)
#         if self.up_factor > 1:
#             g_ = F.interpolate(g_, scale_factor=self.up_factor, mode='bilinear', align_corners=False)
#         c = self.phi(F.relu(l_ + g_)) # batch_sizex1xWxH

#         # compute attn map
#         if self.normalize_attn:
#             a = F.softmax(c.view(N,1,-1), dim=2).view(N,1,W,H)
#         else:
#             a = torch.sigmoid(c)
#         # re-weight the local feature
#         f = torch.mul(a.expand_as(l), l) # batch_sizexCxWxH
#         if self.normalize_attn:
#             output = f.view(N,C,-1).sum(dim=2) # weighted sum
#         else:
#             output = F.adaptive_avg_pool2d(f, (1,1)).view(N,C) # global average pooling
#         return a, output

# class AttnMobileNetV2(nn.Module):
#     def __init__(self, num_classes, normalize_attn=False, dropout=None, freeze_params=False, preprocess_flag=False):
#         super(AttnMobileNetV2, self).__init__()

#         self.preprocess_flag = preprocess_flag
#         net = models.mobilenet_v2()
#         net.load_state_dict(torch.load(os.path.join("/weights"\
#                                                       ,"mobilenet2"
#                                                       ,"mobilenet_v2-b0353104.pth")))

#         # Freeze the parameters if required
#         if freeze_params:
#             for param in net.parameters():
#                 param.requires_grad = False

#         # Extracting layers from MobileNetV2
#         self.conv_block1 = nn.Sequential(*list(net.features.children())[:4])  # Initial layers
#         self.conv_block2 = nn.Sequential(*list(net.features.children())[4:7])  # Middle layers
#         self.conv_block3 = nn.Sequential(*list(net.features.children())[7:14])  # Deeper layers

#         self.pool = AdaptiveAvgPool2d(1)#nn.AdaptiveAvgPool2d(1)
        
#         self.dpt = None
#         if dropout is not None:
#             self.dpt = nn.Dropout(dropout)

#         # Classification layer
#         self.cls = nn.Linear(in_features=1280 + 256 + 128, out_features=num_classes, bias=True)

#         # Initialize the attention blocks defined above
#         self.attn1 = AttentionBlock(128, 1280, 256, 4, normalize_attn=normalize_attn)
#         self.attn2 = AttentionBlock(256, 1280, 128, 2, normalize_attn=normalize_attn)

#         self.reset_parameters(self.cls)
#         self.reset_parameters(self.attn1)
#         self.reset_parameters(self.attn2)

#     def reset_parameters(self, module):
#         for m in module.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0.)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1.)
#                 nn.init.constant_(m.bias, 0.)
#             elif isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, 0., 0.01)
#                 nn.init.constant_(m.bias, 0.)

#     def forward(self, x):
#         block1 = self.conv_block1(x)       # /1
#         pool1 = F.max_pool2d(block1, 2, 2) # /2
#         block2 = self.conv_block2(pool1)   # /2
#         pool2 = F.max_pool2d(block2, 2, 2) # /4
#         block3 = self.conv_block3(pool2)   # /4
#         pool3 = F.max_pool2d(block3, 2, 2) # /8

#         N, __, __, __ = pool3.size()

#         g = self.pool(pool3).view(N, 1280)
#         a1, g1 = self.attn1(pool2, pool3)
#         a2, g2 = self.attn2(pool1, pool3)

#         g_hat = torch.cat((g, g1, g2), dim=1)  # batch_size x C
#         if self.dpt is not None:
#             g_hat = self.dpt(g_hat)
#         out = self.cls(g_hat)

#         return [out, a1, a2]

# class AttnResNet18(nn.Module):
#     def __init__(self, num_classes, normalize_attn=False, dropout=None, freeze_params=False, preprocess_flag=False):
#         super(AttnResNet18, self).__init__()

#         self.preprocess_flag = preprocess_flag
#         net = models.resnet18()#models.resnet18(pretrained=True)
#         net.load_state_dict(torch.load(os.path.join("/weights"\
#                                                       ,"resnet"
#                                                       ,"resnet18-5c106cde.pth")))
#         # Freeze the parameters if required
#         if freeze_params:
#             for param in net.parameters():
#                 param.requires_grad = False

#         # Extracting layers from ResNet18
#         self.conv_block1 = nn.Sequential(*list(net.children())[:3])  # Conv1 and first few layers
#         self.conv_block2 = nn.Sequential(*list(net.children())[3:5])  # Layer1 and Layer2
#         self.conv_block3 = nn.Sequential(*list(net.children())[5])  # Layer3
#         self.conv_block4 = nn.Sequential(*list(net.children())[6])  # Layer4

#         self.pool = nn.AdaptiveAvgPool2d(1)#nn.AvgPool2d(16, stride=1)

#         self.dpt = None
#         if dropout is not None:
#             self.dpt = nn.Dropout(dropout)

#         # Classification layer
#         self.cls = nn.Linear(in_features=512 + 256 + 128, out_features=num_classes, bias=True)

#         # Initialize the attention blocks defined above
#         self.attn1 = AttentionBlock(128, 256, 256, 4, normalize_attn=normalize_attn)
#         self.attn2 = AttentionBlock(64, 256, 128, 2, normalize_attn=normalize_attn)


#         self.reset_parameters(self.cls)
#         self.reset_parameters(self.attn1)
#         self.reset_parameters(self.attn2)

#     def reset_parameters(self, module):
#         for m in module.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0.)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1.)
#                 nn.init.constant_(m.bias, 0.)
#             elif isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, 0., 0.01)
#                 nn.init.constant_(m.bias, 0.)

#     def forward(self, x):

#         block1 = self.conv_block1(x)       # /1
#         pool1 = F.max_pool2d(block1, 2, 2) # /2
#         block2 = self.conv_block2(pool1)   # /2
#         pool2 = F.max_pool2d(block2, 2, 2) # /4
#         block3 = self.conv_block3(pool2)   # /4
#         pool3 = F.max_pool2d(block3, 2, 2) # /8
#         block4 = self.conv_block4(pool3)   # /8
#         pool4 = F.max_pool2d(block4, 2, 2) # /16
#         print(f"Shape of pool3: {pool3.shape}")  # Expected (batch_size, 256, H, W)
#         print(f"Shape of pool4: {pool4.shape}")  # Expected (batch_size, 256, H, W)
#         N, __, __, __ = pool4.size()
#         #print(f"Shape of pool4: {pool4.shape}")
#         #pooled_output = self.pool(pool4)
#         #print(f"Shape after pooling: {pooled_output.shape}")
        
#         #g = self.pool(pool4).view(N, 512)
#         g = self.pool(pool4).view(N, -1)
#         a1, g1 = self.attn1(pool3, pool4)
#         #myline
#         #l_resized = F.interpolate(pool2, size=(8,8), mode='bilinear', align_corners=False)
#         #a2, g2 = self.attn2(l_resized, pool4)
#         a2, g2 = self.attn2(pool2, pool4)
#         g_hat = torch.cat((g, g1, g2), dim=1)  # batch_size x C
#         if self.dpt is not None:
#             g_hat = self.dpt(g_hat)
#         out = self.cls(g_hat)

#         return [out, a1, a2]

class AttnResNet18(nn.Module):
    def __init__(self, num_classes, normalize_attn=False, dropout=None, freeze_params=False, preprocess_flag=False):
        super(AttnResNet18, self).__init__()

        self.preprocess_flag = preprocess_flag
        net = models.resnet18()

        net.load_state_dict(torch.load(os.path.join("/weights"\
                                                               ,"resnet"
                                                               ,"resnet18-5c106cde.pth")))
        # Freeze the parameters if required
        if freeze_params:
            for param in net.parameters():
                param.requires_grad = False

        # Extracting layers from ResNet18
        self.conv_block1 = nn.Sequential(*list(net.children())[:3])  # Conv1 and first few layers
        self.conv_block2 = nn.Sequential(*list(net.children())[3:5])  # Layer1 and Layer2
        self.conv_block3 = nn.Sequential(*list(net.children())[5])  # Layer3
        self.conv_block4 = nn.Sequential(*list(net.children())[6])  # Layer4

        self.pool = nn.AvgPool2d(kernel_size=2, stride=1)

        self.dpt = None
        if dropout is not None:
            self.dpt = nn.Dropout(dropout)

        # Classification layer
        self.cls = nn.Linear(in_features=256 + 128 + 64, out_features=num_classes, bias=True)

        # Initialize the attention blocks defined above
        self.attn1 = AttentionBlock(128, 256, 256, 4, normalize_attn=normalize_attn)
        self.attn2 = AttentionBlock(64, 256, 128, 2, normalize_attn=normalize_attn)

        self.reset_parameters(self.cls)
        self.reset_parameters(self.attn1)
        self.reset_parameters(self.attn2)

    def reset_parameters(self, module):
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.)
                nn.init.constant_(m.bias, 0.)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0., 0.01)
                nn.init.constant_(m.bias, 0.)

    def forward(self, x):
        # print(f"Input size: {x.size()}")
        block1 = self.conv_block1(x)  # /1
        # print(f"After block1: {block1.size()}")

        pool1 = F.max_pool2d(block1, 2, 2)  # /2
        # print(f"After pool1: {pool1.size()}")

        block2 = self.conv_block2(pool1)  # /2
        # print(f"After block2: {block2.size()}")

        pool2 = F.max_pool2d(block2, 2, 2)  # /4
        # print(f"After pool2: {pool2.size()}")

        block3 = self.conv_block3(pool2)  # /4
        # print(f"After block3: {block3.size()}")

        pool3 = F.max_pool2d(block3, 2, 2)  # /8
        # print(f"After pool3: {pool3.size()}")

        block4 = self.conv_block4(pool3)  # /8
        # print(f"After block4: {block4.size()}")

        pool4 = F.max_pool2d(block4, 2, 2)  # /16
        # print(f"After pool4: {pool4.size()}")

        N, __, __, __ = pool4.size()
        # print(f"pool4 reshaped size: {N, 512}")

        g = self.pool(pool4).view(N, -1)
        # print(f"g size after pooling: {g.size()}")

        a1, g1 = self.attn1(pool3, pool4)
        # print(f"Attention1 output sizes - a1: {a1.size()}, g1: {g1.size()}")

        a2, g2 = self.attn2(pool2, pool4)
        # print(f"Attention2 output sizes - a2: {a2.size()}, g2: {g2.size()}")

        g_hat = torch.cat((g, g1, g2), dim=1)  # batch_size x C
        # print(f"g_hat size: {g_hat.size()}")

        if self.dpt is not None:
            g_hat = self.dpt(g_hat)
            # print(f"g_hat size after dropout: {g_hat.size()}")

        out = self.cls(g_hat)
        # print(f"Output size: {out.size()}")

        return [out, a1, a2]

class AttentionBlock(nn.Module):
    def __init__(self, in_features_l, in_features_g, attn_features, up_factor, normalize_attn=True):
        super(AttentionBlock, self).__init__()
        self.up_factor = up_factor
        self.normalize_attn = normalize_attn
        self.W_l = nn.Conv2d(in_channels=in_features_l, out_channels=attn_features, kernel_size=1, padding=0, bias=False)
        self.W_g = nn.Conv2d(in_channels=in_features_g, out_channels=attn_features, kernel_size=1, padding=0, bias=False)
        self.phi = nn.Conv2d(in_channels=attn_features, out_channels=1, kernel_size=1, padding=0, bias=True)

    def forward(self, l, g):
        # print(f"Local feature map (l) shape: {l.size()}")
        # print(f"Global feature map (g) shape: {g.size()}")

        N, C, W, H = l.size()
        l_ = self.W_l(l)
        # print(f"Shape after applying W_l to l: {l_.size()}")

        g_ = self.W_g(g)
        # print(f"Shape after applying W_g to g: {g_.size()}")

        # Explicitly resize g_ to match the spatial dimensions of l_
        g_ = F.interpolate(g_, size=(W, H), mode='bilinear', align_corners=False)
        # print(f"Shape after resizing g_ to match l: {g_.size()}")

        c = self.phi(F.relu(l_ + g_))  # Element-wise addition
        # print(f"Shape of c after applying phi: {c.size()}")

        # Compute attention map
        if self.normalize_attn:
            a = F.softmax(c.view(N, 1, -1), dim=2).view(N, 1, W, H)
            # print(f"Shape of attention map (a) after softmax: {a.size()}")
        else:
            a = torch.sigmoid(c)
            # print(f"Shape of attention map (a) after sigmoid: {a.size()}")

        # Re-weight the local features
        f = torch.mul(a.expand_as(l), l)
        # print(f"Shape of re-weighted local features (f): {f.size()}")

        if self.normalize_attn:
            output = f.view(N, C, -1).sum(dim=2)  # Weighted sum
            # print(f"Output shape after weighted sum: {output.size()}")
        else:
            output = F.adaptive_avg_pool2d(f, (1, 1)).view(N, C)  # Global average pooling
            # print(f"Output shape after global average pooling: {output.size()}")

        return a, output

def get_mobilenet_v2_attention(device, pretrained=False, freeze_params=False, ph=False, dropout=0.3, preprocess_flag=False):
    if pretrained:
        model = AttnMobileNetV2(num_classes=1, normalize_attn=True, dropout=dropout, freeze_params=freeze_params, preprocess_flag=preprocess_flag)
    else:
        raise ValueError("Pretrained flag must be set to True to use MobileNetV2 as a backbone.")
    return model.to(device)

def get_resnet18_attention(device, pretrained=False, freeze_params=False, ph=False, dropout=0.3, preprocess_flag=False):
    if pretrained:
        model = AttnResNet18(num_classes=1, normalize_attn=True, dropout=dropout, freeze_params=freeze_params, preprocess_flag=preprocess_flag)
    else:
        raise ValueError("Pretrained flag must be set to True to use ResNet18 as a backbone.")
    return model.to(device)
