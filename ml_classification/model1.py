from torchvision import datasets, models, transforms
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.autograd import Variable
from utils import (count_parameters)
import os


class AttnVGG13(nn.Module):
    def __init__(self, num_classes, normalize_attn=False, dropout=None
                 , freeze_params=False, preprocess_flag=False):
        super(AttnVGG13, self).__init__()
        # net = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
        # net = models.regnet_y_400mf()
        # print(net)
        # quit()
        self.preprocess_flag = preprocess_flag
        net = models.vgg13_bn()

        net.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"vgg13_bn"
                                                      ,"model.pth")))

        self.freeze_params = freeze_params
        self.conv_block1 = nn.Sequential(*list(net.features.children())[0:6]) #0:6
        self.conv_block2 = nn.Sequential(*list(net.features.children())[7:13]) #7:13
        self.conv_block3 = nn.Sequential(*list(net.features.children())[14:20]) #14:20
        self.conv_block4 = nn.Sequential(*list(net.features.children())[21:27]) #21:27
        self.conv_block5 = nn.Sequential(*list(net.features.children())[28:34]) #28:34

        # 224 (7), 512 ()
        self.pool = nn.AvgPool2d(16, stride=1)

        # if self.preprocess_flag:
        #     self.pool = nn.AvgPool2d(7, stride=1)
        # else:
        #     self.pool = nn.AvgPool2d(4, stride=1)


        self.dpt = None
        if dropout is not None:
            self.dpt = nn.Dropout(dropout)
        self.cls = nn.Linear(in_features=512+512+256, out_features=num_classes, bias=True)

       # initialize the attention blocks defined above
        self.attn1 = AttentionBlock(256, 512, 256, 4, normalize_attn=normalize_attn)
        self.attn2 = AttentionBlock(512, 512, 256, 2, normalize_attn=normalize_attn)


        self.reset_parameters(self.cls)
        self.reset_parameters(self.attn1)
        self.reset_parameters(self.attn2)

        if self.freeze_params:
            self.freeze_params_grad_false()

            # for name, param in self.conv_block2.named_parameters():
            #     param.requires_grad = False
                # if param.requires_grad and 'conv_block1' in name:
                #     print('hi')
                #     param.requires_grad = False
                # if param.requires_grad and 'conv_block2' in name:
                #     print('hi')
                #     param.requires_grad = False

    def re_freeze_params_grad_true(self):
        for name, param in self.conv_block1.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block2.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block3.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block4.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block5.named_parameters():
            param.requires_grad = True

    def freeze_params_grad_false(self):
        for name, param in self.conv_block1.named_parameters():
            param.requires_grad = False

        for name, param in self.conv_block2.named_parameters():
            param.requires_grad = False

        for name, param in self.conv_block3.named_parameters():
            param.requires_grad = False

        # for name, param in self.conv_block4.named_parameters():
        #     param.requires_grad = False
        #
        # for name, param in self.conv_block5.named_parameters():
        #     param.requires_grad = False

        return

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
        block1 = self.conv_block1(x)       # /1
        pool1 = F.max_pool2d(block1, 2, 2) # /2
        block2 = self.conv_block2(pool1)   # /2
        pool2 = F.max_pool2d(block2, 2, 2) # /4
        block3 = self.conv_block3(pool2)   # /4
        pool3 = F.max_pool2d(block3, 2, 2) # /8
        block4 = self.conv_block4(pool3)   # /8
        pool4 = F.max_pool2d(block4, 2, 2) # /16
        block5 = self.conv_block5(pool4)   # /16
        pool5 = F.max_pool2d(block5, 2, 2) # /32
        N, __, __, __ = pool5.size()

        # print(block1.shape, pool1.shape)
        # print(block2.shape, pool2.shape)
        # print(block3.shape, pool3.shape)
        # print(block4.shape, pool4.shape)
        # print(block5.shape, pool5.shape)
        #
        # g = self.pool(pool5)
        #
        # print(g.shape, pool5.shape)
        # quit()

        g = self.pool(pool5).view(N, 512)
        a1, g1 = self.attn1(pool3, pool5)
        a2, g2 = self.attn2(pool4, pool5)

        # print(a1.shape, g1.shape)
        # print(a2.shape, g2.shape)
        #
        # quit()

        g_hat = torch.cat((g, g1, g2), dim=1) # batch_size x C
        if self.dpt is not None:
            g_hat = self.dpt(g_hat)
        out = self.cls(g_hat)

        return [out, a1, a2]

class AttnVGG16(nn.Module):
    def __init__(self, num_classes, normalize_attn=False, dropout=None, freeze_params=False):
        super(AttnVGG16, self).__init__()
        # net = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
        net = models.vgg16_bn()

        net.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"vgg16_bn"
                                                      ,"model.pth")))

        self.freeze_params = freeze_params
        self.conv_block1 = nn.Sequential(*list(net.features.children())[0:6]) #0:6
        self.conv_block2 = nn.Sequential(*list(net.features.children())[7:13]) #7:13
        self.conv_block3 = nn.Sequential(*list(net.features.children())[14:23]) #14:20
        self.conv_block4 = nn.Sequential(*list(net.features.children())[24:33]) #21:27
        self.conv_block5 = nn.Sequential(*list(net.features.children())[34:43]) #28:34
        self.pool = nn.AvgPool2d(4, stride=1)
        self.dpt = None
        if dropout is not None:
            self.dpt = nn.Dropout(dropout)
        self.cls = nn.Linear(in_features=512+512+256, out_features=num_classes, bias=True)

       # initialize the attention blocks defined above
        self.attn1 = AttentionBlock(256, 512, 256, 4, normalize_attn=normalize_attn)
        self.attn2 = AttentionBlock(512, 512, 256, 2, normalize_attn=normalize_attn)


        self.reset_parameters(self.cls)
        self.reset_parameters(self.attn1)
        self.reset_parameters(self.attn2)

        if self.freeze_params:
            self.freeze_params_grad_false()


    def re_freeze_params_grad_true(self):
        for name, param in self.conv_block1.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block2.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block3.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block4.named_parameters():
            param.requires_grad = True

        for name, param in self.conv_block5.named_parameters():
            param.requires_grad = True

    def freeze_params_grad_false(self):
        for name, param in self.conv_block1.named_parameters():
            param.requires_grad = False

        for name, param in self.conv_block2.named_parameters():
            param.requires_grad = False

        return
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
        block1 = self.conv_block1(x)       # /1
        pool1 = F.max_pool2d(block1, 2, 2) # /2
        block2 = self.conv_block2(pool1)   # /2
        pool2 = F.max_pool2d(block2, 2, 2) # /4
        block3 = self.conv_block3(pool2)   # /4
        pool3 = F.max_pool2d(block3, 2, 2) # /8
        block4 = self.conv_block4(pool3)   # /8
        pool4 = F.max_pool2d(block4, 2, 2) # /16
        block5 = self.conv_block5(pool4)   # /16
        pool5 = F.max_pool2d(block5, 2, 2) # /32
        N, __, __, __ = pool5.size()

        g = self.pool(pool5).view(N,512)
        a1, g1 = self.attn1(pool3, pool5)
        a2, g2 = self.attn2(pool4, pool5)

        g_hat = torch.cat((g,g1,g2), dim=1) # batch_size x C
        if self.dpt is not None:
            g_hat = self.dpt(g_hat)
        out = self.cls(g_hat)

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
        N, C, W, H = l.size()
        l_ = self.W_l(l)
        g_ = self.W_g(g)
        if self.up_factor > 1:
            g_ = F.interpolate(g_, scale_factor=self.up_factor, mode='bilinear', align_corners=False)
        c = self.phi(F.relu(l_ + g_)) # batch_sizex1xWxH

        # compute attn map
        if self.normalize_attn:
            a = F.softmax(c.view(N,1,-1), dim=2).view(N,1,W,H)
        else:
            a = torch.sigmoid(c)
        # re-weight the local feature
        f = torch.mul(a.expand_as(l), l) # batch_sizexCxWxH
        if self.normalize_attn:
            output = f.view(N,C,-1).sum(dim=2) # weighted sum
        else:
            output = F.adaptive_avg_pool2d(f, (1,1)).view(N,C) # global average pooling
        return a, output

class Binary_Classifier(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=10, kernel_size=3)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=3)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(720, 1024)
        self.fc2 = nn.Linear(1024, 1)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(x.shape[0],-1)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x

class Net(nn.Module):
    def __init__(self, ph=False):
        super().__init__()
        if ph:
            self.conv1 = nn.Conv2d(4, 6, 5)
        else:
            self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(13456, 1200)
        self.fc2 = nn.Linear(1200, 84)
        self.fc3 = nn.Linear(84, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class regnet_y_400mf_Net_ph(nn.Module):
    def __init__(self, device, pretrained=False, freeze_params=False, ph=False):
        super().__init__()

        self.regnet_y_400mf, nr_filters = get_regnet_y_400mf_for_ph(device, pretrained=pretrained, freeze_params=freeze_params, ph=False)
        self.net_ph = Net_ph(nr_filters)
        self.out_layer = nn.Linear(nr_filters, 1, bias = True)
    def forward(self, x):
        x1 = x[:, :3, :, :]
        x2 = x[:, 3:, :, :]

        x1 = self.regnet_y_400mf(x1)
        x2 = self.net_ph(x2)
        x = self.out_layer(x1*x2)
        return x

class Net_ph(nn.Module):
    def __init__(self, nr_filters):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(13456, 1000)
        # self.fc2 = nn.Linear(1200, 500)
        self.fc3 = nn.Linear(1000, nr_filters)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        # x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def get_vgg13_bn_attention(device, pretrained=False, freeze_params=False, ph=False
                           , dropout=0.3, preprocess_flag=False):

    if pretrained:
        model = AttnVGG13(num_classes=1, normalize_attn=True, dropout=dropout
                          , freeze_params=freeze_params, preprocess_flag=preprocess_flag)
        # weights_default = models.VGG16_BN_Weights.DEFAULT
        # preprocess_from_pretrained = weights_default.transforms()
        weights_default = models.VGG13_BN_Weights.DEFAULT
        preprocess_from_pretrained = weights_default.transforms(antialias=True)

    else:
        model = models.fasterrcnn_resnet50_fpn_v2()

    return model.to(device)

def get_vgg16_bn_attention(device, pretrained=False, freeze_params=False, ph=False, dropout=0.3):

    if pretrained:
        model = AttnVGG16(num_classes=1, normalize_attn=True, dropout=dropout, freeze_params=freeze_params)
        # weights_default = models.VGG16_BN_Weights.DEFAULT
        # preprocess_from_pretrained = weights_default.transforms()
        preprocess_from_pretrained = None
    else:
        model = models.fasterrcnn_resnet50_fpn_v2()

    # print(model)
    # quit()

    return model.to(device), preprocess_from_pretrained

def get_regnet_y_400mf_Net_ph(device, pretrained=False, freeze_params=False, ph=False):
    model = regnet_y_400mf_Net_ph(device, pretrained=pretrained, freeze_params=freeze_params, ph=ph)
    return model.to(device)

def get_cnn(device, ph=False):
    model = Net(ph=ph)
    return model.to(device)

def get_regnet_y_400mf_for_ph(device, pretrained=False, freeze_params=False, ph=False):
    if pretrained:
        # model = models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.DEFAULT)
        model = models.regnet_y_400mf()
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"regnet"
                                                      ,"regnet_y_400mf-c65dace8.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.regnet_y_400mf()

    if ph:
        weight1 = model.stem[0].weight.clone()
        new_first_layer  = nn.Conv2d(4, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        # new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=False)
        model.stem[0] = new_first_layer
    #add a new final layer
    nr_filters = model.fc.in_features  #number of input features of last layer
    # print('nr_filters', nr_filters)
    model.fc = nn.Linear(nr_filters, nr_filters)
    return model.to(device), nr_filters

def get_regnet_y_400mf(device, pretrained=False, freeze_params=False, ph=False):
    if pretrained:
        # model = models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.DEFAULT)
        model = models.regnet_y_400mf()
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"regnet"
                                                      ,"regnet_y_400mf-c65dace8.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.regnet_y_400mf()

    if ph:
        weight1 = model.stem[0].weight.clone()
        new_first_layer  = nn.Conv2d(4, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        # new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=False)
        model.stem[0] = new_first_layer
    #add a new final layer
    nr_filters = model.fc.in_features  #number of input features of last layer
    model.fc = nn.Linear(nr_filters, 1)
    return model.to(device)

def get_effnets(device, pretrained=False, freeze_params=False):
    if pretrained:
        model = models.efficientnet_v2_s()#weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"effnetv2"
                                                     ,"efficientnet_v2_s-dd5fe13b.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.efficientnet_v2_s()
    #add a new final layer
    nr_filters = model.classifier[1].in_features  #number of input features of last layer
    model.classifier[1] = nn.Linear(nr_filters, 1)
    return model.to(device)

def get_effnetm(device, pretrained=False, freeze_params=False):
    if pretrained:
        model = models.efficientnet_v2_m()#weights=models.EfficientNet_V2_M_Weights.DEFAULT)
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"effnetv2"
                                                     ,"efficientnet_v2_m-dc08266a.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.efficientnet_v2_m()
    #add a new final layer
    nr_filters = model.classifier[1].in_features  #number of input features of last layer
    model.classifier[1] = nn.Linear(nr_filters, 1)
    return model.to(device)

def get_vgg13_bn(device, pretrained=False, freeze_params=False, ph=False):
    if pretrained:
        #model = models.vgg13_bn(weights=models.VGG13_BN_Weights.DEFAULT)
        model = models.vgg13_bn()
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"vgg13_bn"
                                                     ,"model.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.vgg13_bn()

    if ph:
        weight1 = model.features[0].weight.clone()
        new_first_layer  = nn.Conv2d(4, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        model.features[0] = new_first_layer
    else:
        weight1 = model.features[0].weight.clone()
        new_first_layer  = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        model.features[0] = new_first_layer

    nr_filters = model.classifier[6].in_features  #number of input features of last layer
    model.classifier[6] = nn.Linear(nr_filters, nr_filters)
    model = nn.Sequential(
    model,
    nn.Tanh(),
    nn.Linear(nr_filters, 1)
    )
    return model.to(device)

def get_resnet50(device, pretrained=False, freeze_params=False, ph=False):
    if pretrained:
        # model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model = models.resnet50()
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"resnet"
                                                      ,"resnet50-19c8e357.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.resnet50()

    #add a new final layer

    if ph:
        weight1 = model.conv1.weight.clone()
        new_first_layer  = nn.Conv2d(4, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        model.conv1 = new_first_layer
    else:
        weight1 = model.conv1.weight.clone()
        new_first_layer  = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        model.conv1 = new_first_layer

    nr_filters = model.fc.in_features  #number of input features of last layer
    model.fc = nn.Linear(nr_filters, 1)
    return model.to(device)

def get_resnet101(device, pretrained=False, freeze_params=False, ph=False):
    if pretrained:
        # model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        model = models.resnet101()
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                      ,"resnet"
                                                      ,"resnet101-63fe2227.pth")))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.resnet101()

    if ph:
        weight1 = model.conv1.weight.clone()
        new_first_layer  = nn.Conv2d(4, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        model.conv1 = new_first_layer
    else:
        weight1 = model.conv1.weight.clone()
        new_first_layer  = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False).requires_grad_()
        new_first_layer.weight[:, :3, :, :].data[...] = Variable(weight1, requires_grad=True)
        model.conv1 = new_first_layer

    #add a new final layer
    nr_filters = model.fc.in_features  #number of input features of last layer
    model.fc = nn.Linear(nr_filters, 1)
    return model.to(device)

def get_mnasnet0_5(device, pretrained=False, freeze_params=False):
    if pretrained:
        model = models.mnasnet0_5(weights=models.MNASNet0_5_Weights.DEFAULT)
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.mnasnet0_5()

    #add a new final layer
    nr_filters = model.classifier[1].in_features  #number of input features of last layer
    model.classifier[1] = nn.Linear(nr_filters, nr_filters)
    model = nn.Sequential(
    model,
    nn.Tanh(),
    nn.Linear(nr_filters, 1)
    )
    return model.to(device)

def get_squeezenet1_1(device, pretrained=False, freeze_params=False):
    if pretrained:
        model = models.squeezenet1_1(weights=models.queezeNet1_1_Weights.DEFAULT)
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False
    else:
        model = models.squeezenet1_1()
    #add a new final layer
    model = nn.Sequential(
    model,
    nn.Tanh(),
    nn.Linear(1000, 1)
    )
    return model.to(device)


def get_resnet18(device, pretrained=False, freeze_params=False):
    if pretrained:
        model = models.resnet18()
        model.load_state_dict(torch.load(os.path.join("/weights"\
                                                               ,"resnet"
                                                               ,"resnet18-5c106cde.pth")))
        # print(count_parameters(model))
        #freeze all params
        if freeze_params:
            for params in model.parameters():
                params.requires_grad = False

    else:
        model = models.resnet18()

    #add a new final layer
    nr_filters = model.fc.in_features  #number of input features of last layer
    model.fc = nn.Linear(nr_filters, 1)
    return model.to(device)

