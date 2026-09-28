import torch
from torch import nn


def make_model():
    # The architecture table does not specify BN layers; no BN is added.
    layers = []
    for i, (k, stride, ci, co) in enumerate([(7,2,3,32),(5,1,32,64),(3,2,64,128),(1,1,128,256),(3,2,256,256),(1,1,256,512)]):
        layers.extend([nn.Conv2d(ci, co, k, stride, k//2, bias=False), nn.ReLU(inplace=True)])
        if i == 0:
            layers.append(nn.MaxPool2d(3, stride=2, padding=1))
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512,256), nn.ReLU(inplace=True), nn.Linear(256,100)])
    return nn.Sequential(*layers).eval()
