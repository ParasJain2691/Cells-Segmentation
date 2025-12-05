import os, cv2
import numpy as np
import pandas as pd
import random, tqdm
import seaborn as sns
import matplotlib.pyplot as plt
import simplejson
import argparse

import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as album

import segmentation_models_pytorch as smp
from segmentation_models_pytorch import utils
import ssl
import wandb

def to_tensor(x, **kwargs):
    return x.transpose(2, 0, 1).astype('float32')

def get_preprocessing(preprocessing_fn=None):
    """Construct preprocessing transform    
    Args:
        preprocessing_fn (callable): data normalization function 
            (can be specific for each pretrained neural network)
    Return:
        transform: albumentations.Compose
    """   
    _transform = []
    if preprocessing_fn:
        _transform.append(album.Lambda(image=preprocessing_fn))
    _transform.append(album.Lambda(image=to_tensor, mask=to_tensor))
        
    return album.Compose(_transform)



class_names = ['cells']
class_rgb_values = [[255,255,255]]

print('All dataset classes and their corresponding RGB values in labels:')
print('Class Names: ', class_names)
print('Class RGB values: ', class_rgb_values)

#select_classes = ['background', 'hair']
select_classes = class_names

# Get RGB values of required classes
select_class_indices = [class_names.index(cls.lower()) for cls in select_classes]
select_class_rgb_values =  np.array(class_rgb_values)[select_class_indices]

print('Selected classes and their corresponding RGB values in labels:')
print('Class Names: ', class_names)
print('Class RGB values: ', class_rgb_values)


ENCODER = 'resnet50'
ENCODER_WEIGHTS = 'imagenet'
CLASSES = class_names
ACTIVATION = 'sigmoid' # could be None for logits or 'softmax2d' for multiclass segmentation

# create segmentation model with pretrained encoder
model = smp.Unet(
    encoder_name=ENCODER, 
    encoder_weights=ENCODER_WEIGHTS, 
    classes=len(CLASSES), 
    activation=ACTIVATION
    #aux_params = {"classes" : len(CLASSES), "pooling" : "max", "dropout" : 0.25}
)

preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.load("/home/paras/Desktop/Medical CPU/medical_image_pipeline/work_dirs/MID/DIC_HELA/resnet/Tuning/best_model.pth", map_location=DEVICE)


img = cv2.imread("/home/paras/Desktop/Medical CPU/Test Images Folder/DIC-C2DH-HeLa/01/t000.tif")
# ch = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
image = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
im = get_preprocessing(preprocessing_fn)(image = img)['image']
xtensor = torch.from_numpy(im).to(DEVICE).unsqueeze(0)

pred_mask = model(xtensor)
pred_mask = pred_mask.detach().squeeze().cpu().numpy()

print(np.unique(pred_mask[pred_mask>0.5]).sum())

pred_mask[pred_mask>=0.5] = 1.0
pred_mask[pred_mask<0.5] = 0.0
pred_mask = pred_mask*255.0

mask = cv2.imread("/home/paras/Desktop/Medical CPU/data_prepared/ISBI_data/masks/1.png", cv2.IMREAD_UNCHANGED)


img = np.transpose(img, (2, 0, 1))

img = np.expand_dims(img, axis = 0)
# img = img.astype(np.float32)/255.0
img = torch.from_numpy(img)






pred = model(img.float())

np_arr = pred.detach().numpy()

np_arr = np.resize(np_arr, (512, 512))



# np_arr = np_arr/255
# np_arr = np_arr*255
# print(np.max(np_arr), np.min(np_arr))
# np_arr[np_arr>0.1] = 255.0



conc = np.concatenate((image, pred_mask), axis=1)

# plt.imshow(np_arr)
plt.imshow(conc)
plt.show()

