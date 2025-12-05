import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageSequence
import glob

DATA_PATH = './'

def has_transparency(img):
    if img.info.get("transparency", None) is not None:
        return True
    if img.mode == "P":
        transparent = img.info.get("transparency", -1)
        for _, index in img.getcolors():
            if index == transparent:
                return True
    elif img.mode == "RGBA":
        extrema = img.getextrema()
        if extrema[3][0] < 255:
            print("has_transparency")
            return True
    print("no_transparency")
    return False

def visualize_pred(x, y_true, title1="Original", title2="True", title3="Predicted", cmap='gray'):
    fig = plt.figure()
    fig.set_figheight(15)
    fig.set_figwidth(15)
    
    ax = plt.subplot(1, 2, 1)
    ax.set_title(title1)
    ax.imshow(np.squeeze(x), cmap=cmap)

    ax = plt.subplot(1, 2, 2)
    ax.set_title(title2)
    ax.imshow(np.squeeze(y_true), cmap=cmap)

    
    ctr = 1
    file = 'plots_' + str(ctr) + '.png'
    while os.path.isfile(file):
        ctr += 1
        file = 'plots_' + str(ctr) + '.png'
    plt.savefig(file, bbox_inches='tight')
    
    plt.show()

if __name__ == "__main__":
    img_dir = [glob.glob('./01/*.tif'), glob.glob('./02/*.tif')]
    gt_dir = [glob.glob('./01_ST/SEG/man_seg*.tif'), glob.glob('./02_ST/SEG/man_seg*.tif')]
    i=0
    for img_folder, gt_folder in zip(img_dir, gt_dir):
        for im_name, gt_name in zip(img_folder, gt_folder):
            i+=1
            print(im_name, gt_name)
            # Read image and gt using Image.open
            img = Image.open(im_name)
            gt = Image.open(gt_name)
            print(img.size, gt.size)
            has_transparency(img)
            has_transparency(gt)
            x = np.array(img)
            y = np.array(gt)
            y[y > 0] = 255
            x = np.array(x, dtype = np.float32) / 255
            y = np.array(y, dtype = np.float32) / 255
            # print(x.ndim, y.ndim)
            # Create a new images folder
            if not os.path.exists('images'):
                os.makedirs('images')
            # Create a new masks folder
            if not os.path.exists('masks'):
                os.makedirs('masks')

            # Convert 32 bit to 8 bit
            x = (x * 255).astype(np.uint8)
            y = (y * 255).astype(np.uint8)
            # print(x.ndim, y.ndim)
            # Save images and masks
            cv2.imwrite('images/' + str(i) + '.tif', x)
            cv2.imwrite('masks/' + str(i) + '.tif', y)
            

            # cv2.imshow('x', x)
            # cv2.imshow('y', y)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            # visualize_pred(x, y, title1="Original", title2="True", cmap='gray')
