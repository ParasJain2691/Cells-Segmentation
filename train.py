#/home/sathya/DL/dataset/hqset

import os, cv2
import numpy as np
import pandas as pd
import random, tqdm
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

from utils.scripts_fn import visualize, one_hot_encode, reverse_one_hot, colour_code_segmentation, HairDataset,\
     get_training_augmentation, get_validation_augmentation, to_tensor, get_preprocessing, get_training_augmentation_phc, \
        get_validation_augmentation_phc

ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

parser = argparse.ArgumentParser(description='Optional app description')
# Required positional argument
# parser.add_argument('--work-dirs', type=str,
#                     help='Directory to store the model and other files', default='temp_dir', required=True)
parser.add_argument('--config', dest='config', help='Config file to use',
                        default='configs/config.yaml')

if __name__ == "__main__":
    args = parser.parse_args()
    cfg_from_file(args.config)
    print(cfg.TRAIN.MODEL.ENCODER)
    print(cfg.WANDB)
    WANDB_NAME = cfg.TRAIN.MODEL.SEGMENTATION_MODEL + '_' + cfg.TRAIN.MODEL.ENCODER + '_' + cfg.TRAIN.MODEL.LOSS

    if cfg.TRAIN.WANDB == True:
        try:
            wandb.login(key=cfg.WANDB.API_KEY)
            anonymous = None
            
        except:
            anonymous = "must"
            print('To use your W&B account,\nGo to Add-ons -> Secrets and provide your W&B access token. Use the Label name as WANDB. \nGet your W&B access token from here: https://wandb.ai/authorize')
            # CHeck if directory exists, if not create it
        finally:
            wandb.init(project=cfg.WANDB.PROJECT_NAME, entity=cfg.WANDB.ENTITY, name = WANDB_NAME)

    if not os.path.exists(cfg.WORK_DIR):
        print("Work Directory does not exist, creating it")
        os.makedirs(cfg.WORK_DIR)
    else:
        print("Work Directory exists, using it")


    #DATA_DIR = '/home/sathya/DL/dataset/hqset/'
    DATA_DIR = cfg.DATASETS.DATA_DIR
    #DATA_DIR = "/home/sathya/DL/dataset/small_hairstyle_data/hqset/small/"	#Sample dataset
    #DATA_DIR = "../dataset/sample_mini"
    x_train_dir = os.path.join(DATA_DIR, cfg.DATASETS.TRAIN.IMAGE_DIR)
    y_train_dir = os.path.join(DATA_DIR, cfg.DATASETS.TRAIN.MASK_DIR)

    x_valid_dir = os.path.join(DATA_DIR, cfg.DATASETS.VALIDATION.IMAGE_DIR)
    y_valid_dir = os.path.join(DATA_DIR, cfg.DATASETS.VALIDATION.MASK_DIR)

    x_test_dir = os.path.join(DATA_DIR, cfg.DATASETS.TEST.IMAGE_DIR)
    y_test_dir = os.path.join(DATA_DIR, cfg.DATASETS.TEST.MASK_DIR)

    #class_names = ['background', 'hair']
    #class_rgb_values = [[0,0,0],[255,255,255]]
    class_names = cfg.DATASETS.CLASS_NAMES
    class_rgb_values = cfg.DATASETS.PALLETTES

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
    



    dataset = HairDataset(x_train_dir, y_train_dir, class_rgb_values=select_class_rgb_values)
    random_idx = random.randint(0, len(dataset)-1)
    image, mask = dataset[2]

    visualize(
        original_image = image,
        ground_truth_mask = colour_code_segmentation(reverse_one_hot(mask), select_class_rgb_values),
        one_hot_encoded_mask = reverse_one_hot(mask)
    )


    #ENCODER = 'resnet101'
    #ENCODER = 'resnext101_32x8d'
    #ENCODER = 'se_resnet101'
    ENCODER =  cfg.TRAIN.MODEL.ENCODER
    ENCODER_WEIGHTS = cfg.TRAIN.MODEL.ENCODER_WEIGHTS
    CLASSES = class_names
    ACTIVATION = 'sigmoid' # could be None for logits or 'softmax2d' for multiclass segmentation

    # create segmentation model with pretrained encoder
    if cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'PAN':
        model = smp.PAN(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'FPN':
        model = smp.FPN(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'Unet':
        model = smp.Unet(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'Linknet':
        model = smp.Linknet(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'PSPNet':
        model = smp.PSPNet(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'DeepLabV3':
        model = smp.DeepLabV3(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'DeepLabV3Plus':
        model = smp.DeepLabV3Plus(
            encoder_name=ENCODER, 
            encoder_weights=None,  #Changed to None for swin
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'UnetPlusPlus':
        model = smp.UnetPlusPlus(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    elif cfg.TRAIN.MODEL.SEGMENTATION_MODEL == 'MAnet':
        model = smp.MAnet(
            encoder_name=ENCODER, 
            encoder_weights=ENCODER_WEIGHTS, 
            classes=len(CLASSES), 
            activation=ACTIVATION,
        )

    
    preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)
    if DATA_DIR.split('/')[-1].startswith('Ph'):
        # Get train and val dataset instances
        train_dataset = HairDataset(
            x_train_dir, y_train_dir, 
            augmentation=get_training_augmentation_phc(),
            preprocessing=get_preprocessing(preprocessing_fn),
            class_rgb_values=select_class_rgb_values,
        )

        valid_dataset = HairDataset(
            x_valid_dir, y_valid_dir, 
            augmentation=get_validation_augmentation_phc(), 
            preprocessing=get_preprocessing(preprocessing_fn),
            class_rgb_values=select_class_rgb_values,
        )
    else:
        # Get train and val dataset instances
        train_dataset = HairDataset(
            x_train_dir, y_train_dir, 
            augmentation=get_training_augmentation(),
            preprocessing=get_preprocessing(preprocessing_fn),
            class_rgb_values=select_class_rgb_values,
        )

        valid_dataset = HairDataset(
            x_valid_dir, y_valid_dir, 
            augmentation=get_validation_augmentation(), 
            preprocessing=get_preprocessing(preprocessing_fn),
            class_rgb_values=select_class_rgb_values,
        )

    # Get train and val data loaders
    train_loader = DataLoader(train_dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, num_workers=cfg.TRAIN.NUM_WORKERS)
    valid_loader = DataLoader(valid_dataset, batch_size=cfg.VALIDATION.BATCH_SIZE, shuffle=False, num_workers=cfg.VALIDATION.NUM_WORKERS)


    # Set flag to train the model or not. If set to 'False', only prediction is performed (using an older model checkpoint)
    TRAINING = True

    # Set num of epochs
    EPOCHS = cfg.TRAIN_HYPERPARAMS.EPOCHS

    # Set device: `cuda` or `cpu`
    device = cfg.TRAIN.DEVICE
    if device == 'cuda':
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        DEVICE = torch.device('cpu')
    print(DEVICE)
    # define loss function
    #loss = smp.utils.losses.DiceLoss()
    #loss = smp.utils.losses.DiceLoss() + smp.utils.losses.BCELoss()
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

    # define optimizer
    if cfg.TRAIN_HYPERPARAMS.OPTIMIZER == 'adam':
        optimizer = torch.optim.Adam([ 
            dict(params=model.parameters(), lr=3*0.0001),
        ])
    elif cfg.TRAIN_HYPERPARAMS.OPTIMIZER == 'sgd':
        optimizer = torch.optim.SGD([ 
            dict(params=model.parameters(), lr=0.0001, nestrov=True)
        ])
    elif cfg.TRAIN_HYPERPARAMS.OPTIMIZER == 'adamw':
        optimizer = torch.optim.AdamW([ 
            dict(params=model.parameters(), lr=3*0.0001),
        ])

    if cfg.TRAIN_HYPERPARAMS.SCHEDULER == 'onecyclelr':
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimizer, pct_start=0.1, div_factor=1e3, 
        #                                         max_lr=1e-2, epochs=EPOCHS, steps_per_epoch=len(train_loader))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimizer, pct_start = cfg.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS.pct_start, div_factor=cfg.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS.div_factor, 
                                                max_lr=cfg.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS.max_lr, epochs=EPOCHS, steps_per_epoch=len(train_loader))
    
    elif cfg.TRAIN_HYPERPARAMS.SCHEDULER == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=cfg.TRAIN_HYPERPARAMS.EPOCHS, eta_min=0.001)


    elif cfg.TRAIN_HYPERPARAMS.SCHEDULER == 'reduce':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer)
    
    elif cfg.TRAIN_HYPERPARAMS.SCHEDULER == 'expo':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.75)
   
    # load best saved model checkpoint from previous commit (if present)
    #if os.path.exists('../input/deeplabv3-efficientnetb4-frontend-using-pytorch/best_model.pth'):
    #    model = torch.load('../input/deeplabv3-efficientnetb4-frontend-using-pytorch/best_model.pth', map_location=DEVICE)

    train_epoch = smp.utils.train.TrainEpoch(
        model, 
        loss=loss, 
        metrics=metrics, 
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        wandb_status = cfg.TRAIN.WANDB,
        verbose=True,
    )

    valid_epoch = smp.utils.train.ValidEpoch(
        model, 
        loss=loss, 
        metrics=metrics, 
        device=DEVICE,
        wandb_status = cfg.VALIDATION.WANDB,
        verbose=True,
    )


    #train_txt = open('./work_dirs/DLv3plus_sample/train_logger.txt', 'w', encoding='utf-8')
    #valid_txt = open('./work_dirs/DLv3plus_sample/val_logger.txt','w', encoding='utf-8')
    if cfg.TRAIN.WANDB:
        wandb.watch(model)
    if TRAINING:

        best_iou_score = 0.0
        train_logs_list, valid_logs_list = [], []

        for i in range(0, EPOCHS):
            train_txt = open(cfg.WORK_DIR+'/'+'train_logger.txt', 'a+', encoding='utf-8')
            valid_txt = open(cfg.WORK_DIR+'/'+'val_logger.txt','a+', encoding='utf-8')

            # Perform training & validation
            print('\nEpoch: {}'.format(i))
            train_logs = train_epoch.run(train_loader)
            valid_logs = valid_epoch.run(valid_loader)
            if cfg.TRAIN.WANDB:
                if cfg.TRAIN.MODEL.LOSS == 'dice':
                    wandb.log({"train_loss": train_logs['dice_loss'], "val_loss": valid_logs['dice_loss']})
                elif cfg.TRAIN.MODEL.LOSS == 'bce':
                    wandb.log({"train_loss": train_logs['bce_loss'], "val_loss": valid_logs['bce_loss']})
                elif cfg.TRAIN.MODEL.LOSS == 'bce_dice':
                    wandb.log({"train_loss": train_logs['dice_loss + bce_loss'], "val_loss": valid_logs['dice_loss + bce_loss']})
                elif cfg.TRAIN.MODEL.LOSS == "softbce":
                    wandb.log({"train_loss": train_logs['SoftBCELoss'], "val_loss": valid_logs['SoftBCELoss']})
                    
                ## Optional
                #wandb.watch(model)
                wandb.log({"train_iou_score": train_logs["iou_score"]})
                wandb.log({"train_fscore": train_logs["fscore"]})
                wandb.log({"train_accuracy": train_logs["accuracy"]})

                wandb.log({"val_iou_score": valid_logs["iou_score"]})
                wandb.log({"val_fscore": valid_logs["fscore"]})   
                wandb.log({"val_accuracy": valid_logs["accuracy"]})

            train_logs_list.append(train_logs)
            valid_logs_list.append(valid_logs)
            simplejson.dump(train_logs_list, train_txt)
            simplejson.dump(valid_logs_list, valid_txt)
            train_txt.close()
            valid_txt.close()
            
            # Save model if a better val IoU score is obtained
            if best_iou_score < valid_logs['iou_score']:
                best_iou_score = valid_logs['iou_score']
                torch.save(model, cfg.WORK_DIR+'/'+'best_model.pth')
                print('Model saved!')
                   
        torch.save(model, cfg.WORK_DIR+'/'+'latest_model.pth')
        print('Model saved after completion of all the epochs')


    test_epoch = smp.utils.train.ValidEpoch(
        model,
        loss=loss, 
        metrics=metrics, 
        device=DEVICE,
        verbose=True,
    )
    test_dataset = HairDataset(
        x_test_dir, 
        y_test_dir, 
    #    augmentation=get_validation_augmentation(), 
        preprocessing=get_preprocessing(preprocessing_fn),
        class_rgb_values=select_class_rgb_values,
    )

    test_dataloader = DataLoader(test_dataset)
    valid_logs = test_epoch.run(test_dataloader)
    print("Evaluation on Test Data: ")
    print(f"Mean IoU Score: {valid_logs['iou_score']:.4f}")
    #print(f"Mean Dice Loss: {valid_logs['dice_loss']:.4f}")


    train_logs_df = pd.DataFrame(train_logs_list)
    valid_logs_df = pd.DataFrame(valid_logs_list)
    print(train_logs_df.T)
    train_logs_df.T.to_csv(cfg.WORK_DIR+'/'+'train_logs.csv')
    valid_logs_df.T.to_csv(cfg.WORK_DIR+'/'+'valid_logs.csv')


    
