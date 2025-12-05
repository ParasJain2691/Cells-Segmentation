#/home/sathya/DL/dataset/hqset
#########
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
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


parser = argparse.ArgumentParser(description='Optional app description')
# Required positional argument
parser.add_argument('--work-dirs', type=str,
                    help='Directory to store the model and other files', default='temp_dir', required=True)

work_dirs = "/home/paras/Desktop/Medical CPU/medical_image_pipeline/work_dirs/MID/DIC_HELA/resnet/Tuning"
if __name__ == "__main__":
    # args = parser.parse_args()

    try:
        wandb.login(key="d1ab1ca41726335f479dcda90158af7b31ac6a01")
        anonymous = None
    except:
        anonymous = "must"
        print('To use your W&B account,\nGo to Add-ons -> Secrets and provide your W&B access token. Use the Label name as WANDB. \nGet your W&B access token from here: https://wandb.ai/authorize')
        # CHeck if directory exists, if not create it
    if not os.path.exists(work_dirs):
        print("Work Directory does not exist, creating it")
        os.makedirs(work_dirs)
    else:
        print("Work Directory exists, using it")


    wandb.init(project="medical_images", entity="mid-analysis", name="ISBI-effb4")

    # DATA_DIR = '/home/sathya/DL/dataset/hqset/'
    #DATA_DIR = "/home/sathya/DL/dataset/small_hairstyle_data/hqset/small/"	#Sample dataset
    DATA_DIR = "/home/paras/Desktop/Medical CPU/data_prepared/DIC-C2DH-HeLa"
    x_train_dir = os.path.join(DATA_DIR, 'images')
    y_train_dir = os.path.join(DATA_DIR, 'masks')

    x_valid_dir = os.path.join(DATA_DIR, 'validation/images')
    y_valid_dir = os.path.join(DATA_DIR, 'validation/masks')

    x_test_dir = os.path.join(DATA_DIR, 'images')
    y_test_dir = os.path.join(DATA_DIR, 'masks')

    #class_names = ['background', 'hair']
    #class_rgb_values = [[0,0,0],[255,255,255]]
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

    v_count = 0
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
        plt.savefig(work_dirs+'/'+str(v_count)+'_img.png')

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


    dataset = HairDataset(x_train_dir, y_train_dir, class_rgb_values=select_class_rgb_values)
    random_idx = random.randint(0, len(dataset)-1)
    image, mask = dataset[2]

    # visualize(
    #     original_image = image,
    #     ground_truth_mask = colour_code_segmentation(reverse_one_hot(mask), select_class_rgb_values),
    #     one_hot_encoded_mask = reverse_one_hot(mask)
    # )


    #Defining augmentations
    def get_training_augmentation():
        transform = ([
            album.OneOf([
            album.HorizontalFlip(p=0.7),
            album.VerticalFlip(p=0.7),
            album.RandomRotate90(p=0.5)
            ], p=0.75),

            album.OneOf([
            album.RandomSizedCrop(min_max_height=(256, 426), height=512, width=512, p=0.5)
            ], p=0.75),


            album.OneOf([
            album.ElasticTransform(p=0.75),
            album.GridDistortion(p=0.75)
            #album.OpticalDistortion(p=0.25)
            ], p=0.3),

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
        ], p=0.25)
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

    # def get_training_augmentation():
    #     train_transform = [    
    #         album.RandomCrop(height=512, width=512, always_apply=True),
    #         album.MedianBlur(blur_limit=3, always_apply=False, p=0.1),
    #         album.OneOf(
    #             [
    #                 album.HorizontalFlip(p=0.5),
    #                 album.VerticalFlip(p=1),
    #                 album.RandomRotate90(p=0.75),
    #             ],
    #             p=0.75,
    #         ),
    #         album.RandomBrightnessContrast(p=0.2),
    #         album.OneOf(
    #             [
    #                 album.RandomGamma(p=0.4),
    #                 album.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.4),
    #                 album.CLAHE(p=0.35),
    #                 album.ColorJitter(p=0.5),
    #             ],
    #             p=0.4,
    #         ),
    #         album.Downscale(scale_min=0.25, scale_max=0.25, p=0.2),
    #         album.OneOf([
    #             album.GridDistortion(num_steps=5, distort_limit=0.05, p=1.0),
    # #             A.OpticalDistortion(distort_limit=0.05, shift_limit=0.05, p=1.0),
    #             album.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0)
    #         ], p=0.25),
    #     ]
    #     return album.Compose(train_transform)


    # def get_validation_augmentation():   
    #     # Add sufficient padding to ensure image is divisible by 32
    # #    test_transform = [
    # #        album.PadIfNeeded(min_height=1024, min_width=1024, always_apply=True, border_mode=0),

    # #    ]
    # #    return album.Compose(test_transform)
    #     return 



    


    


    #VIsualize augmented masks
    augmented_dataset = HairDataset(
        x_train_dir, y_train_dir, 
        augmentation=get_training_augmentation(),
        class_rgb_values=select_class_rgb_values,
    )

    random_idx = random.randint(0, len(augmented_dataset)-1)

    # Different augmentations on a random image/mask pair (256*256 crop)
    # for i in range(3):
    #     image, mask = augmented_dataset[random_idx]
    #     visualize(
    #         original_image = image,
    #         ground_truth_mask = colour_code_segmentation(reverse_one_hot(mask), select_class_rgb_values),
    #         one_hot_encoded_mask = reverse_one_hot(mask)
        # )


    #ENCODER = 'resnet101'
    #ENCODER = 'resnext101_32x8d'
    # ENCODER = 'se_resnet101'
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
        #aux_params = {"classes" : len(CLASSES}, "pooling" : "max", "dropout" : 0.25}
    )

    preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)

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
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    valid_loader = DataLoader(valid_dataset, batch_size=8, shuffle=False, num_workers=2)


    # Set flag to train the model or not. If set to 'False', only prediction is performed (using an older model checkpoint)
    TRAINING = True

    # Set num of epochs
    EPOCHS = 300

    # Set device: `cuda` or `cpu`
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # define loss function
    #loss = smp.utils.losses.DiceLoss()
    loss = smp.utils.losses.BCELoss() #+ 0.4*smp.utils.losses.DiceLoss()  
    # define metrics
    metrics = [
        smp.utils.metrics.IoU(threshold=0.5),
        smp.utils.metrics.Fscore(threshold=0.5),
        smp.utils.metrics.Accuracy(threshold=0.5),
        smp.utils.metrics.Recall(),
        smp.utils.metrics.Precision()
    ]

    # define optimizer
    
    #optimizer = torch.optim.SGD([dict(params=model.parameters(), lr=0.001, nesterov=True)])
    optimizer = torch.optim.AdamW([ 
        dict(params=model.parameters(), lr=0.001),
    ])

    # define learning rate scheduler (not used in this NB)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.001, steps_per_epoch=len(train_loader), epochs=EPOCHS, pct_start=0.25)
    
    #scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=1, T_mult=2, eta_min=5e-5)
    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer) #pct_start=0.1, div_factor=1e3, 
    #                                         max_lr=1e-2, epochs=EPOCHS, steps_per_epoch=len(train_loader))
    # load best saved model checkpoint from previous commit (if present)
    if os.path.exists(work_dirs + '/best_model.pth'):
        model = torch.load(work_dirs + '/best_model.pth', map_location=DEVICE)
        print("Loaded prev Model!!!")
    else:
        print("No prev model!!!")
    wandb.config = {
    "learning_rate": 0.001,
    "epochs": 300,
    "batch_size": 8,
    "architecture": "Unet",
    "encoder": "resnet50",
    "encoder_weights": "imagenet",
    "activation": "sigmoid",
    "loss_name": "DiceLoss+BCELoss",
    "optimizer": "AdamW",
    "scheduler": "ReduceLROnPlateau",
    }
    wandb.watch(model)
    train_epoch = smp.utils.train.TrainEpoch(
        model, 
        loss=loss, 
        metrics=metrics, 
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        verbose=True,
    )

    valid_epoch = smp.utils.train.ValidEpoch(
        model, 
        loss=loss, 
        metrics=metrics, 
        device=DEVICE,
        verbose=True,
    )


    #train_txt = open('./work_dirs/DLv3plus_sample/train_logger.txt', 'w', encoding='utf-8')
    #valid_txt = open('./work_dirs/DLv3plus_sample/val_logger.txt','w', encoding='utf-8')

    if TRAINING:

        best_iou_score = 0.0
        train_logs_list, valid_logs_list = [], []

        for i in range(0, EPOCHS):
            train_txt = open(work_dirs+'/'+'train_logger.txt', 'a+', encoding='utf-8')
            valid_txt = open(work_dirs+'/'+'val_logger.txt','a+', encoding='utf-8')

            # Perform training & validation
            # Create a wandb logger variable

            print('\nEpoch: {}'.format(i))
            
            #Create wandb logger variable for each batch in epoch
            


            train_logs = train_epoch.run(train_loader)
            valid_logs = valid_epoch.run(valid_loader)
            wandb.log({"train_loss": train_logs["bce_loss"]})  # + dice_loss

            # Optional
            # wandb.watch(model)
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
                torch.save(model, work_dirs+'/'+'best_model.pth')
                print('Model saved!')
            #scheduler.step(valid_logs)
    #    mean_loss = sum(loss)/len(loss)
        
        torch.save(model, work_dirs+'/'+'latest_model.pth')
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
    train_logs_df.T.to_csv(work_dirs+'/'+'train_logs.csv')
    valid_logs_df.T.to_csv(work_dirs+'/'+'valid_logs.csv')

