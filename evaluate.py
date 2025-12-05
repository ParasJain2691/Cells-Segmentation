#/home/sathya/DL/dataset/hqset
# import pycuda.driver as cuda
# import pycuda.autoinit
# from pycuda.compiler import SourceModule
import os, cv2
import numpy as np
import pandas as pd
import random, tqdm
import seaborn as sns
import matplotlib.pyplot as plt
import glob
import random
import time
import pickle
import json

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
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
torch.cuda.empty_cache()

from utils.scripts_fn import visualize, one_hot_encode, reverse_one_hot, colour_code_segmentation, HairDataset,\
     get_training_augmentation, get_validation_augmentation, to_tensor, get_preprocessing, HairDatasetSubset

parser = argparse.ArgumentParser(description='Optional app description')
# Required positional argument
parser.add_argument('--config', dest='config', help='Config file to use',
                        default='configs/config.yaml')


if __name__ == '__main__':
    args = parser.parse_args()
    cfg_from_file(args.config)
    # print(cfg)
    device = torch.device(cfg.TRAIN.DEVICE)
    if not os.path.exists(cfg.WORK_DIR):
        print("Work Directory does not exist, creating it")
        os.makedirs(cfg.WORK_DIR)
    else:
        print("Work Directory exists, using it")
    
    results_path = cfg.WORK_DIR + '/' + cfg.EVALUATE.RESULTS_FOLDER + '/' + cfg.EVALUATE.MODE + '/' + cfg.EVALUATE.LOADED_MODEL_TYPE + '/' + cfg.EVALUATE.MODEL.SEGMENTATION_MODELS + '_' + cfg.EVALUATE.MODEL.ENCODER + '_' + cfg.EVALUATE.MODEL.LOSS + '/'
    print("Results will be saved in: ", results_path)
    # Set device: `cuda` or `cpu`
    device = cfg.TRAIN.DEVICE
    if device == 'cuda':
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        DEVICE = torch.device('cpu')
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
    # Load pickle file
    with open('files_filtered.pickle', 'rb') as f:
        files = pickle.load(f)


    DATA_DIR = cfg.DATASETS.DATA_DIR
    x_test_dir = os.path.join(DATA_DIR, cfg.DATASETS.TEST.IMAGE_DIR)
    y_test_dir = os.path.join(DATA_DIR, cfg.DATASETS.TEST.MASK_DIR)
    print(x_test_dir)
    print(len(x_test_dir), len(y_test_dir))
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

    if cfg.TRAIN.MODEL.LOSS == 'dice':
        loss = smp.utils.losses.DiceLoss()
    elif cfg.TRAIN.MODEL.LOSS == 'bce':
        loss = smp.utils.losses.BCELoss()
    elif cfg.TRAIN.MODEL.LOSS == 'bce_dice':
        loss = smp.utils.losses.DiceLoss() + smp.utils.losses.BCELoss()            
    elif cfg.TRAIN.MODEL.LOSS == 'softbce':
        loss = smp.losses.SoftBCEWithLogitsLoss()
        loss.__name__ = 'SoftBCELoss'

    # define metrics
    metrics = [
        smp.utils.metrics.IoU(threshold=0.5),
        smp.utils.metrics.Fscore(threshold=0.5),
        smp.utils.metrics.Accuracy(threshold=0.5),
        smp.utils.metrics.Recall(),
        smp.utils.metrics.Precision()
    ]                

    if cfg.EVALUATE.MODE == 'hairstyle':
        hair_dict = files[0]
        test_df = pd.DataFrame(columns=['hairstyle_name', 'iou_score','fscore', 'accuracy', 'count'])
        # Create a global text file to store the results
        if not os.path.exists(results_path):
            os.makedirs(results_path)
        test_data_all = open(results_path + '/test_data_hairstyle.txt', 'w+', encoding='utf-8')
        for basestyle, img_lst in hair_dict.items():
            print('basestyle: ', basestyle)
            test_data_all.write('basestyle: ' + basestyle + '\n')
            
            # Get the full path of the images and masks
            img_lst_full = [os.path.join(x_test_dir, img) for img in img_lst]
            mask_lst_full = [os.path.join(y_test_dir, img) for img in img_lst]
            print(len(img_lst_full), len(mask_lst_full))
            test_epoch = smp.utils.train.ValidEpoch(
                model,
                loss=loss, 
                metrics=metrics, 
                device=DEVICE,
                wandb_status=False,
                verbose=True,
            )
            test_dataset = HairDatasetSubset(
                img_lst_full, 
                mask_lst_full, 
                preprocessing=get_preprocessing(preprocessing_fn),
                class_rgb_values=select_class_rgb_values,
            )

            test_dataloader = DataLoader(test_dataset, batch_size=cfg.EVALUATE.BATCH_SIZE, shuffle=False, num_workers=cfg.EVALUATE.NUM_WORKERS)
            #wandb.watch(model)

            valid_logs = test_epoch.run(test_dataloader)
            print("Evaluation on Test Data: ")
            test_data_all.write("Evaluation on Test Data: " + '\n')
            test_data_all.write(str(valid_logs) + '\n')
            test_df = test_df.append({'hairstyle_name': basestyle, 'iou_score': valid_logs['iou_score'], 'fscore': valid_logs['fscore'], 'accuracy': valid_logs['accuracy'], 'count': len(img_lst_full)}, ignore_index=True)
            test_df.to_csv(results_path + '/test_data_hairstyle.csv', index=False)
        test_data_all.close()

    elif cfg.EVALUATE.MODE == 'color':
        color_dict = files[1]
        test_df = pd.DataFrame(columns=['color', 'iou_score','fscore', 'accuracy', 'count'])
        # Create a global text file to store the results
        if not os.path.exists(results_path):
            os.makedirs(results_path)
        test_data_all = open(results_path + '/test_data_color.txt', 'w+', encoding='utf-8')
        for color, img_lst in color_dict.items():
            print('color: ', color)
            test_data_all.write('color: ' + color + '\n')
            
            # Get the full path of the images and masks
            img_lst_full = [os.path.join(x_test_dir, img) for img in img_lst]
            mask_lst_full = [os.path.join(y_test_dir, img) for img in img_lst]
            print(len(img_lst_full), len(mask_lst_full))
            test_epoch = smp.utils.train.ValidEpoch(
                model,
                loss=loss, 
                metrics=metrics, 
                device=DEVICE,
                wandb_status=False,
                verbose=True,
            )
            test_dataset = HairDatasetSubset(
                img_lst_full, 
                mask_lst_full, 
                preprocessing=get_preprocessing(preprocessing_fn),
                class_rgb_values=select_class_rgb_values,
            )

            test_dataloader = DataLoader(test_dataset, batch_size=cfg.EVALUATE.BATCH_SIZE, shuffle=False, num_workers=cfg.EVALUATE.NUM_WORKERS)
            #wandb.watch(model)

            valid_logs = test_epoch.run(test_dataloader)
            print("Evaluation on Test Data: ")
            test_data_all.write("Evaluation on Test Data: " + '\n')
            test_data_all.write(str(valid_logs) + '\n')
            test_df = test_df.append({'color': color, 'iou_score': valid_logs['iou_score'], 'fscore': valid_logs['fscore'], 'accuracy': valid_logs['accuracy'], 'count': len(img_lst_full)}, ignore_index=True)
            test_df.to_csv(results_path + '/test_data_color.csv', index=False)
        test_data_all.close()

        
    elif cfg.EVALUATE.MODE == 'length':
        length_dict = files[2]
        test_df = pd.DataFrame(columns=['length', 'iou_score','fscore', 'accuracy', 'count'])
        # Create a global text file to store the results
        if not os.path.exists(results_path):
            os.makedirs(results_path)
        test_data_all = open(results_path + '/test_data_length.txt', 'w+', encoding='utf-8')
        for length, img_lst in length_dict.items():
            print('length: ', length)
            test_data_all.write('length: ' + length + '\n')
            
            # Get the full path of the images and masks
            img_lst_full = [os.path.join(x_test_dir, img) for img in img_lst]
            mask_lst_full = [os.path.join(y_test_dir, img) for img in img_lst]
            print(len(img_lst_full), len(mask_lst_full))
            test_epoch = smp.utils.train.ValidEpoch(
                model,
                loss=loss, 
                metrics=metrics, 
                device=DEVICE,
                wandb_status=False,
                verbose=True,
            )
            test_dataset = HairDatasetSubset(
                img_lst_full, 
                mask_lst_full, 
                preprocessing=get_preprocessing(preprocessing_fn),
                class_rgb_values=select_class_rgb_values,
            )

            test_dataloader = DataLoader(test_dataset, batch_size=cfg.EVALUATE.BATCH_SIZE, shuffle=False, num_workers=cfg.EVALUATE.NUM_WORKERS)
            #wandb.watch(model)

            valid_logs = test_epoch.run(test_dataloader)
            print("Evaluation on Test Data: ")
            test_data_all.write("Evaluation on Test Data: " + '\n')
            test_data_all.write(str(valid_logs) + '\n')
            test_df = test_df.append({'length': length, 'iou_score': valid_logs['iou_score'], 'fscore': valid_logs['fscore'], 'accuracy': valid_logs['accuracy'], 'count': len(img_lst_full)}, ignore_index=True)
            test_df.to_csv(results_path + '/test_data_length.csv', index=False)
        test_data_all.close()

    elif cfg.EVALUATE.MODE == 'curl':
        curls_dict = files[3]
        test_df = pd.DataFrame(columns=['curls', 'iou_score','fscore', 'accuracy', 'count'])
        # Create a global text file to store the results
        if not os.path.exists(results_path):
            os.makedirs(results_path)
        test_data_all = open(results_path + '/test_data_curls.txt', 'w+', encoding='utf-8')
        for curls, img_lst in curls_dict.items():
            print('curls: ', curls)
            test_data_all.write('curls: ' + curls + '\n')
            
            # Get the full path of the images and masks
            img_lst_full = [os.path.join(x_test_dir, img) for img in img_lst]
            mask_lst_full = [os.path.join(y_test_dir, img) for img in img_lst]
            print(len(img_lst_full), len(mask_lst_full))
            test_epoch = smp.utils.train.ValidEpoch(
                model,
                loss=loss, 
                metrics=metrics, 
                device=DEVICE,
                wandb_status=False,
                verbose=True,
            )
            test_dataset = HairDatasetSubset(
                img_lst_full, 
                mask_lst_full, 
                preprocessing=get_preprocessing(preprocessing_fn),
                class_rgb_values=select_class_rgb_values,
            )

            test_dataloader = DataLoader(test_dataset, batch_size=cfg.EVALUATE.BATCH_SIZE, shuffle=False, num_workers=cfg.EVALUATE.NUM_WORKERS)
            #wandb.watch(model)

            valid_logs = test_epoch.run(test_dataloader)
            print("Evaluation on Test Data: ")
            test_data_all.write("Evaluation on Test Data: " + '\n')
            test_data_all.write(str(valid_logs) + '\n')
            test_df = test_df.append({'curls': curls, 'iou_score': valid_logs['iou_score'], 'fscore': valid_logs['fscore'], 'accuracy': valid_logs['accuracy'], 'count': len(img_lst_full)}, ignore_index=True)
            test_df.to_csv(results_path + '/test_data_curls.csv', index=False)
        test_data_all.close()

    else:
        print("Invalid Evaluation Mode")
        raise ValueError
