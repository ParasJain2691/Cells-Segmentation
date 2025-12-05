#/home/sathya/DL/dataset/hqset
# import pycuda.driver as cuda
# import pycuda.autoinit
# from pycuda.compiler import SourceModule
import os, cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import random
import pickle

import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as album
from easydict import EasyDict as edict
from configs.config import cfg, cfg_from_file
import segmentation_models_pytorch as smp
from segmentation_models_pytorch import utils
import ssl
import argparse
import wandb
from PIL import Image, ImageDraw, ImageFont, ImageSequence

ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
torch.cuda.empty_cache()

from utils.scripts_fn import visualize, one_hot_encode, reverse_one_hot, colour_code_segmentation, HairDataset,\
     get_training_augmentation, get_validation_augmentation, to_tensor, get_preprocessing, HairDatasetSubset, get_overlay

parser = argparse.ArgumentParser(description='Optional app description')
# Required positional argument
parser.add_argument('--config', dest='config', help='Config file to use',
                        default='configs/config.yaml')

if __name__ == '__main__':
    args = parser.parse_args()
    cfg_from_file(args.config)
    # print(cfg)
    if not os.path.exists(cfg.WORK_DIR):
        print("Work Directory does not exist, creating it")
        os.makedirs(cfg.WORK_DIR)
    else:
        print("Work Directory exists, using it")
    
    results_path = cfg.WORK_DIR + '/' + cfg.EVALUATE.RESULTS_FOLDER + '/' + cfg.EVALUATE.MODE + '/' + cfg.EVALUATE.LOADED_MODEL_TYPE + '/' + cfg.EVALUATE.MODEL.SEGMENTATION_MODELS + '_' + cfg.EVALUATE.MODEL.ENCODER + '_' + cfg.EVALUATE.MODEL.LOSS + '/'
    print("Results will be saved in: ", results_path)
    # Set device: `cuda` or `cpu`
    device = cfg.TEST.DEVICE
    if device == 'cuda':
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        DEVICE = torch.device('cpu' if torch.cuda.is_available() else 'cpu')
    print(DEVICE)
    print(cfg.WORK_DIR)
    model_pth = os.path.join(cfg.WORK_DIR, cfg.EVALUATE.LOADED_MODEL_TYPE+'_model.pth')
    print(model_pth)
    if os.path.exists(model_pth):
        model = torch.load(model_pth, map_location=DEVICE)
        print("Trained model loaded")
    else:
        print("Trained model does not exist, please use another trained model")
        exit()

    class_names = ['hair']
    class_rgb_values = [[255,255,255]]

    print('All dataset classes and their corresponding RGB values in labels:')
    print('Class Names: ', class_names)
    print('Class RGB values: ', class_rgb_values)
    #select_classes = ['background', 'hair']
    select_classes = class_names
    select_class_indices = [class_names.index(cls.lower()) for cls in select_classes]
    select_class_rgb_values =  np.array(class_rgb_values)[select_class_indices]
    
    print('Selected classes and their corresponding RGB values in labels:')
    print('Class Names: ', class_names)
    print('Class RGB values: ', class_rgb_values)

    ENCODER =  cfg.EVALUATE.MODEL.ENCODER
    ENCODER_WEIGHTS = cfg.EVALUATE.MODEL.ENCODER_WEIGHTS
    CLASSES = class_names
    ACTIVATION = 'sigmoid' # could be None for logits or 'softmax2d' for multiclass segmentation
    
    preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)


    if cfg.TEST.SINGLE_IMAGE == True:
        im_path = cfg.TEST.SINGLE_IMAGE_PATH
        cfg.WORK_DIR = cfg.WORK_DIR.replace('\\', '/')
        im_path = im_path.replace('\\', '/')
        # Load image
        img = cv2.imread(im_path)
        ori_img = img.copy()
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_shape = img.shape
        # phc -> width = 704, height = 544
        work_dir = str(cfg.WORK_DIR)
        # Resize image
        if 'phc' in work_dir.lower():
            img = cv2.resize(img, (704, 544))
        else:
            img = cv2.resize(img, (512, 512))
        # Preprocessing
        img = get_preprocessing(preprocessing_fn)(image=img)['image']
        # Convert to tensor
        xtensor = torch.from_numpy(img).to(DEVICE).unsqueeze(0)
        # Predict mask
        pred_mask = model(xtensor)
        # Convert to numpy
        pred_mask = pred_mask.detach().squeeze().cpu().numpy()
        # Create a folder to save the results
        if not os.path.exists(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER):
            os.makedirs(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER)            

        if cfg.TEST.MODE == 'sigmoid':
            pred_mask = pred_mask*255
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (img_shape[1], img_shape[0]))
            print(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0])
            cv2.imwrite(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0] + '_pred_sigmoid.png', pred_mask)
        elif cfg.TEST.MODE == 'binary':
            pred_mask = pred_mask*255
            pred_mask[pred_mask >= 0.5] = 1
            pred_mask[pred_mask < 0.5] = 0
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (img_shape[1], img_shape[0]))
            print(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0])
            cv2.imwrite(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0] + '_pred_binary.png', pred_mask)
        elif cfg.TEST.MODE == 'both':
            pred_mask = pred_mask*255
            pred_mask_sigmoid = pred_mask.astype(np.uint8)
            pred_mask_sigmoid = cv2.resize(pred_mask_sigmoid, (img_shape[1], img_shape[0]))
            pred_mask_binary = pred_mask.copy()
            pred_mask_binary[pred_mask_binary >= 0.5] = 1
            pred_mask_binary[pred_mask_binary < 0.5] = 0
            pred_mask_binary = pred_mask_binary.astype(np.uint8)
            pred_mask_binary = cv2.resize(pred_mask_binary, (img_shape[1], img_shape[0]))
            print(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0])
            cv2.imwrite(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0] + '_pred_sigmoid.png', pred_mask_sigmoid)
            cv2.imwrite(cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_path.split('/')[-1].split('.')[0] + '_pred_binary.png', pred_mask_binary)
        else:
            print("Please select a valid mode")
            exit()
    else:
        im_dir = cfg.TEST.IMAGE_DIR
        im_dir = im_dir.replace('\\', '/')
        cfg.WORK_DIR = cfg.WORK_DIR.replace('\\', '/')

        print("Image directory: ", im_dir)
        im_folder_nm = im_dir.split('/')[-1]
        im_names = glob.glob(im_dir + '/*.*')
        save_path = cfg.WORK_DIR + '/' + cfg.TEST.RESULTS_FOLDER + '/' + im_folder_nm + '/'
        save_path = save_path.replace('\\', '/')
        save_path = save_path.replace('//', '/')        
        if not os.path.exists(save_path):
            os.makedirs(save_path)        
        for im_name in im_names:
            # Load image
            img = cv2.imread(im_name)
            ori_img = img.copy()
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_shape = img.shape
            # Resize image
            img = cv2.resize(img, (1024, 1024))
            # Preprocessing
            img = get_preprocessing(preprocessing_fn)(image=img)['image']
            # Convert to tensor
            xtensor = torch.from_numpy(img).to(DEVICE).unsqueeze(0)
            # Predict mask
            pred_mask = model(xtensor)
            # Convert to numpy
            pred_mask = pred_mask.detach().squeeze().cpu().numpy()
            pred_mask = pred_mask*255
            pred_mask_binary = pred_mask.copy()
            pred_mask_binary[pred_mask_binary >= 127.5] = 255
            pred_mask_binary[pred_mask_binary < 127.5] = 0
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask_binary = pred_mask_binary.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (img_shape[1], img_shape[0]))
            pred_mask_binary = cv2.resize(pred_mask_binary, (img_shape[1], img_shape[0]))

            im_name = im_name.replace('\\', '/')
            im_name = im_name.replace('//', '/')
           
            if cfg.TEST.MODE == 'sigmoid':
                print(save_path + im_name.split('/')[-1].split('.')[0])
                cv2.imwrite(save_path + im_name.split('/')[-1].split('.')[0] + '_pred_sigmoid.png', pred_mask)
            elif cfg.TEST.MODE == 'binary':
                print(save_path + im_name.split('/')[-1].split('.')[0])
                cv2.imwrite(save_path + im_name.split('/')[-1].split('.')[0] + '_pred_binary.png', pred_mask)
            elif cfg.TEST.MODE == 'both':
                print(save_path + im_name.split('/')[-1].split('.')[0])
                cv2.imwrite(save_path + im_name.split('/')[-1].split('.')[0] + '_pred_sigmoid.png', pred_mask)
                cv2.imwrite(save_path + im_name.split('/')[-1].split('.')[0] + '_pred_binary.png', pred_mask_binary)
            else:
                print("Please select a valid mode")
                exit()

                
            if cfg.TEST.OVERLAY == True:
                overlay_pred = get_overlay(Image.fromarray(ori_img), Image.fromarray(pred_mask_binary))
                print(save_path + im_name.split('/')[-1].split('.')[0])
                cv2.imwrite(save_path + im_name.split('/')[-1].split('.')[0] + '_overlay.png', overlay_pred)