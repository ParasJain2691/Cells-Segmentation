import os
import os.path as osp
import numpy as np
# `pip install easydict` if you don't have it
from easydict import EasyDict as edict

_C = edict()
# Consumers can get config by:
#   from fast_rcnn_config import cfg
cfg = _C

# The default config for this project
_C.MODE = 'train'         # 'binary_mask' or 'train' or 'test' or 'eval'
_C.WORK_DIR = 'work_dirs/'  # 'work_dirs/'



_C.TRAIN = edict()
_C.TRAIN.WANDB = False
_C.TRAIN.DEVICE = 'cuda'
_C.TRAIN.AUGMENTATION = True
_C.TRAIN.MODEL = edict()
_C.TRAIN.MODEL.ENCODER = "resnet34"
_C.TRAIN.MODEL.LOSS = "bce_dice"    # bce_dice, bce, dice, lovasz, tversky
_C.TRAIN.MODEL.ENCODER_WEIGHTS = "imagenet"
_C.TRAIN.MODEL.SEGMENTATION_MODEL = "PAN"
_C.TRAIN.BATCH_SIZE = 8
_C.TRAIN.NUM_WORKERS = 4

_C.WANDB = edict()
_C.WANDB.API_KEY = 'your_api_key'
_C.WANDB.PROJECT_NAME = 'your_project_name'
_C.WANDB.ENTITY = 'your_entity'

_C.VALIDATION = edict()
_C.VALIDATION.WANDB = False
_C.VALIDATION.DEVICE = 'cuda'
_C.VALIDATION.AUGMENTATION = True
_C.VALIDATION.MODEL = edict()
_C.VALIDATION.MODEL.ENCODER = "resnet34"
_C.VALIDATION.MODEL.LOSS = "bce_dice"    # bce_dice, bce, dice, lovasz, tversky
_C.VALIDATION.MODEL.ENCODER_WEIGHTS = "imagenet"
_C.VALIDATION.MODEL.SEGMENTATION_MODEL = "PAN"
_C.VALIDATION.BATCH_SIZE = 8
_C.VALIDATION.NUM_WORKERS = 4

_C.DATASETS = edict()
_C.DATASETS.NUM_CLASSES = 1
_C.DATASETS.CLASS_NAMES = ['hair']
_C.DATASETS.PALLETTES = [[255,255,255]]
_C.DATASETS.DATA_DIR = 'data/'
_C.DATASETS.TRAIN = edict()
_C.DATASETS.TRAIN.IMAGE_DIR = "data/train/images"
_C.DATASETS.TRAIN.MASK_DIR = "data/train/masks"
_C.DATASETS.VALIDATION = edict()
_C.DATASETS.VALIDATION.IMAGE_DIR = "data/valid/images"
_C.DATASETS.VALIDATION.MASK_DIR = "data/valid/masks"
_C.DATASETS.TEST = edict()
_C.DATASETS.TEST.IMAGE_DIR = "data/test/images"
_C.DATASETS.TEST.MASK_DIR = "data/test/masks"

_C.TRAIN_HYPERPARAMS = edict()
_C.TRAIN_HYPERPARAMS.EPOCHS = 100
_C.TRAIN_HYPERPARAMS.LR = 0.0001
_C.TRAIN_HYPERPARAMS.WEIGHT_DECAY = 0.0001
_C.TRAIN_HYPERPARAMS.OPTIMIZER = 'adamw'
_C.TRAIN_HYPERPARAMS.SCHEDULER = 'onecyclelr'

if _C.TRAIN_HYPERPARAMS.SCHEDULER == 'onecyclelr':
    _C.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS = edict()
    _C.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS.max_lr = 0.001
    _C.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS.pct_start = 0.08
    _C.TRAIN_HYPERPARAMS.SCHEDULER_PARAMS.div_factor = 1000

_C.EVALUATE = edict()
_C.EVALUATE.DEVICE = 'cuda'
_C.EVALUATE.MODE = 'hairstyle'                                                  # 'hairstyle', 'curl', 'length', 'color'
_C.EVALUATE.LOADED_MODEL_TYPE = 'best'                                          # 'best' or 'latest'
_C.EVALUATE.MODEL = edict()
_C.EVALUATE.MODEL.ENCODER = "timm-mobilenetv3_small_minimal_100"
_C.EVALUATE.MODEL.LOSS = "bce_dice"    # bce_dice, bce, dice, lovasz, tversky
_C.EVALUATE.MODEL.ENCODER_WEIGHTS = "imagenet"
_C.EVALUATE.MODEL.SEGMENTATION_MODELS = "PSPNet"
_C.EVALUATE.BATCH_SIZE = 1
_C.EVALUATE.NUM_WORKERS = 0
_C.EVALUATE.RESULTS_FOLDER = 'results'                                         # results folder

_C.TEST = edict()
_C.TEST.DEVICE = 'cuda'
_C.TEST.LOADED_MODEL_TYPE = 'best'                                             # 'best' or 'latest'
_C.TEST.MODE = 'sigmoid'                                                       # 'sigmoid' or 'binary' or 'both'
_C.TEST.MODEL = edict()
_C.TEST.MODEL.ENCODER = "timm-mobilenetv3_small_minimal_100"
_C.TEST.MODEL.LOSS = "bce_dice"    # bce_dice, bce, dice, lovasz, tversky
_C.TEST.MODEL.ENCODER_WEIGHTS = "imagenet"
_C.TEST.MODEL.SEGMENTATION_MODELS = "PSPNet"
_C.TEST.BATCH_SIZE = 1
_C.TEST.NUM_WORKERS = 0
_C.TEST.RESULTS_FOLDER = 'inference_results'                                   # inference results folder
_C.TEST.IMAGE_DIR = 'data/test/images'                                    # test image folder
_C.TEST.SINGLE_IMAGE = False                                                   # True or False
_C.TEST.SINGLE_IMAGE_PATH = 'data/test/images/000000000000.jpg'                # single image path
_C.TEST.OVERLAY = False                                                        # True or False


def _merge_a_into_b(a, b):
    """Merge config dictionary a into config dictionary b, clobbering the
    options in b whenever they are also specified in a.
    """
    if type(a) is not edict:
        return

    for k, v in a.items():
        # a must specify keys that are in b
        if not k in b:   #.has_key(k):
            print(k)
            raise KeyError('{} is not a valid config key'.format(k))

        # the types must match, too
        old_type = type(b[k])
        if old_type is not type(v):
            if isinstance(b[k], np.ndarray):
                v = np.array(v, dtype=b[k].dtype)
            else:
                raise ValueError(('Type mismatch ({} vs. {}) '
                                'for config key: {}').format(type(b[k]),
                                                            type(v), k))

        # recursively merge dicts
        if type(v) is edict:
            try:
                _merge_a_into_b(a[k], b[k])
            except:
                print('Error under config key: {}'.format(k))
                raise
        else:
            b[k] = v



def cfg_from_file(filename):
    """Load a config file and merge it into the default options."""
    import yaml
    with open(filename, 'r') as f:
        yaml_cfg = edict(yaml.safe_load(f))

    _merge_a_into_b(yaml_cfg, _C)