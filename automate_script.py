import os
import os.path as osp
import numpy as np
# `pip install easydict` if you don't have it
from easydict import EasyDict as edict
import argparse

from configs.config import cfg, cfg_from_file



parser = argparse.ArgumentParser(description='Optional app description')
# Required positional argument
# parser.add_argument('--work-dirs', type=str,
#                     help='Directory to store the model and other files', default='temp_dir', required=True)
parser.add_argument('--config', dest='config', help='Config file to use',
                        default='configs/config.yaml')

if __name__ == '__main__':
    args = parser.parse_args()
    cfg_from_file(args.config)
    print(cfg)
    if cfg.MODE == 'train':
        print('Training')
        # Run the train.py
        os.system('python train.py --config ' + args.config)

    elif cfg.MODE == 'test':
        print('Testing')
        # Run the test.py
        os.system('python test.py --config ' + args.config)

    elif cfg.MODE == 'eval':
        print('Evaluating')
        # Run the evaluate.py
        os.system('python evaluate.py --config ' + args.config)
