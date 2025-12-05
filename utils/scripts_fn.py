#/home/sathya/DL/dataset/hqset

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
from easydict import EasyDict as edict
from configs.config import cfg, cfg_from_file
from PIL import Image, ImageDraw, ImageSequence
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"



# helper function for data visualization
def visualize(**images):
    """
    Plot images in one row
    """
    n_images = len(images)
    plt.figure(figsize=(20,8))
    for idx, (name, image) in enumerate(images.items()):
        plt.subplot(1, n_images, idx + 1)
        plt.xticks([]); 
        plt.yticks([])
        # get title from the parameter names
        plt.title(name.replace('_',' ').title(), fontsize=20)
        plt.imshow(image)
    #plt.show()

# Perform one hot encoding on label
def one_hot_encode(label, label_values):
    """
    Convert a segmentation image label array to one-hot format
    by replacing each pixel value with a vector of length num_classes
    # Arguments
        label: The 2D array segmentation image label
        label_values
        
    # Returns
        A 2D array with the same width and hieght as the input, but
        with a depth size of num_classes
    """
    semantic_map = []
    for colour in label_values:
        equality = np.equal(label, colour)
        class_map = np.all(equality, axis = -1)
        semantic_map.append(class_map)
    semantic_map = np.stack(semantic_map, axis=-1)

    return semantic_map
    
# Perform reverse one-hot-encoding on labels / preds
def reverse_one_hot(image):
    """
    Transform a 2D array in one-hot format (depth is num_classes),
    to a 2D array with only 1 channel, where each pixel value is
    the classified class key.
    # Arguments
        image: The one-hot format image 
        
    # Returns
        A 2D array with the same width and hieght as the input, but
        with a depth size of 1, where each pixel value is the classified 
        class key.
    """
    x = np.argmax(image, axis = -1)
    return x

# Perform colour coding on the reverse-one-hot outputs
def colour_code_segmentation(image, label_values):
    """
    Given a 1-channel array of class keys, colour code the segmentation results.
    # Arguments
        image: single channel array where each value represents the class key.
        label_values

    # Returns
        Colour coded image for segmentation visualization
    """
    colour_codes = np.array(label_values)
    x = colour_codes[image.astype(int)]

    return x

class HairDataset(torch.utils.data.Dataset):

    """
    
    Args:
        images_dir (str): path to images folder
        masks_dir (str): path to segmentation masks folder
        class_rgb_values (list): RGB values of select classes to extract from segmentation mask
        augmentation (albumentations.Compose): data transfromation pipeline 
            (e.g. flip, scale, etc.)
        preprocessing (albumentations.Compose): data preprocessing 
            (e.g. noralization, shape manipulation, etc.)
    
    """
    
    def __init__(
            self, 
            images_dir, 
            masks_dir, 
            class_rgb_values=None, 
            augmentation=None, 
            preprocessing=None,
    ):
        
        self.image_paths = [os.path.join(images_dir, image_id) for image_id in sorted(os.listdir(images_dir))]
        self.mask_paths = [os.path.join(masks_dir, image_id) for image_id in sorted(os.listdir(masks_dir))]

        self.class_rgb_values = class_rgb_values
        self.augmentation = augmentation
        self.preprocessing = preprocessing
    
    def __getitem__(self, i):
        # print(self.image_paths[i])

        # read images and masks
        image = cv2.cvtColor(cv2.imread(self.image_paths[i]), cv2.COLOR_BGR2RGB)
        mask = cv2.cvtColor(cv2.imread(self.mask_paths[i]), cv2.COLOR_BGR2RGB)
        
        # one-hot-encode the mask
        mask = one_hot_encode(mask, self.class_rgb_values).astype('float')
        
        # apply augmentations
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
        
        # apply preprocessing
        if self.preprocessing:
            sample = self.preprocessing(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
            
        return image, mask
        
    def __len__(self):
        # return length of 
        return len(self.image_paths)

class HairDatasetSubset(torch.utils.data.Dataset):

    """
    
    Args:
        images_dir (str): path to images folder
        masks_dir (str): path to segmentation masks folder
        class_rgb_values (list): RGB values of select classes to extract from segmentation mask
        augmentation (albumentations.Compose): data transfromation pipeline 
            (e.g. flip, scale, etc.)
        preprocessing (albumentations.Compose): data preprocessing 
            (e.g. noralization, shape manipulation, etc.)
    
    """
    
    def __init__(
            self, 
            img_lst_full, 
            mask_lst_full, 
            class_rgb_values=None, 
            augmentation=None, 
            preprocessing=None,
    ):
        
        self.image_paths = sorted(img_lst_full)
        self.mask_paths = sorted(mask_lst_full)

        self.class_rgb_values = class_rgb_values
        self.augmentation = augmentation
        self.preprocessing = preprocessing
    
    def __getitem__(self, i):
        # print(self.image_paths[i])
        # read images and masks
        image = cv2.cvtColor(cv2.imread(self.image_paths[i]), cv2.COLOR_BGR2RGB)
        mask = cv2.cvtColor(cv2.imread(self.mask_paths[i]), cv2.COLOR_BGR2RGB)
        
        # one-hot-encode the mask
        mask = one_hot_encode(mask, self.class_rgb_values).astype('float')
        
        # apply augmentations
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
        
        # apply preprocessing
        if self.preprocessing:
            sample = self.preprocessing(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
            
        return image, mask
        
    def __len__(self):
        # return length of 
        return len(self.image_paths)


#Defining augmentations
def get_training_augmentation():
    transform = ([
        album.OneOf([
        album.HorizontalFlip(p=0.7),
        album.VerticalFlip(p=0.7),
        album.RandomRotate90(p=0.5)
        ], p=0.60),

        album.OneOf([
        album.RandomSizedCrop(min_max_height=(256, 426), height=512, width=512, p=0.5)
        ], p=0.45),

        album.Cutout(num_holes=12, max_h_size=12, max_w_size=12, p=0.55),
        album.OneOf([
        album.ElasticTransform(p=0.75),
        album.GridDistortion(p=0.5),
        album.UnsharpMask(p=0.1)
        #album.OpticalDistortion(p=0.25)
        ], p=0.75),

        album.OneOf([
        album.CLAHE(p=0.2),
        album.Equalize(p=0.5),
        #album.ColorJitter(p=0.2)
        ], p=0.1)
        ])
    return album.Compose(transform)

def get_validation_augmentation():
    transform = ([
        album.OneOf([
        album.VerticalFlip(p=0.75),
        album.HorizontalFlip(p=0.75)
        ], p=0.20),
    ])
    return album.Compose(transform)

#Defining augmentations
def get_training_augmentation_phc():
    transform = ([
        album.PadIfNeeded(min_height=544, min_width=704),
        album.OneOf([
            album.HorizontalFlip(p=0.75),
            album.VerticalFlip(p=0.75),
            album.SafeRotate(p=0.75)
        ], p=0.75),
        album.OneOf([
            #album.CropAndPad(percent=-0.2, p=0.2),
            # album.ShiftScaleRotate(p=0.2, value = [512,512], mask_value = [512,512]),
            album.RandomResizedCrop(height = 544, width=704,p=0.2),
            # album.Posterize(p=0.05),
            #album.RandomSizedCrop(min_max_height=(456, 696), height=520, width=696, p=0.75),
            album.UnsharpMask(p=0.75)
            #album.PadIfNeeded(min_height=1024, min_width=1024, p=0.5)
        ],p=0.5),
        album.OneOf([
            album.ElasticTransform(p=0.75),
            album.GridDistortion(p=0.75)
            # album.OpticalDistortion(p=0.25)
        ], p=0.3),
        album.OneOf([
            album.CLAHE(p=0.2),
            album.Equalize(p=0.2),
            album.RandomBrightnessContrast(p=0.4),
        ], p=0.5)
    ])
    return album.Compose(transform)

def get_validation_augmentation_phc():
    transform = ([
        album.PadIfNeeded(min_height=544, min_width=704),
        album.OneOf([
            album.VerticalFlip(p=0.75),
            album.HorizontalFlip(p=0.75)
        ], p=0.40),
    ])
    return album.Compose(transform)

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


def get_overlay(im, pred_mask, thickness = 3):
    im = np.array(im.convert('RGB'))
    im_shape = im.shape
    mask_overlay = pred_mask.convert('RGB')

    mask = np.array(mask_overlay.convert('L'))
    
    mask_overlay = np.array(mask_overlay)
    mask_overlay[mask == 255] = (255, 0, 0)
    mask_overlay = cv2.copyMakeBorder(mask_overlay, thickness, thickness, thickness, thickness, cv2.BORDER_CONSTANT, value=(0,255,0))
    mask_overlay = np.array(cv2.resize(mask_overlay, (im_shape[1], im_shape[0])))

    mask_blended = im//2 + mask_overlay//2.5

    mask_res = np.where(mask[:,:,np.newaxis], mask_blended, im)
    # int32
    mask_res = mask_res.astype('uint8')
    
    return mask_res


