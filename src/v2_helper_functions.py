import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np
import pandas as pd

# display list of images with image channel handling
def display_image(*imgs):
    n = len(imgs)
    fig, ax = plt.subplots(figsize=(15, 5))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        if len(imgs[i].shape) == 2:  # grayscale
            plt.imshow(imgs[i], cmap='gray')
        else:  # color
            plt.imshow(cv.cvtColor(imgs[i], cv.COLOR_BGR2RGB))
        plt.axis('off')
    return fig, ax

def load_trials(
        folderpath, 
        config,
        bulb_type,
        success_only=True, 
        normalize=True,
        index_col="Latest: Time (s)", 
        voltage_column='Latest: Potential (V)', 
        voltage_threshold=1.5,
        chop_range = [-0.05, 0.10],
    ):
    trials = []
    for test in config['tests']:
        if bulb_type.upper() == test['bulb_type'].upper():
            if success_only and not test['success']:
                continue

            df = pd.read_csv(f"{folderpath}/{test['filename']}", index_col=index_col)

            if normalize:
                # Normalize luminosity by background
                for column in df.columns:
                    df[column] -= df[column].min()
                
                #Normalize time by voltage drop
                df.index -= df.index[
                    np.where(df[voltage_column]<=voltage_threshold)[0][0]
                ]

                # Chop data to specified range
                df = df[(df.index >= chop_range[0]) & (df.index <= chop_range[1])]
                

            trials.append({
                'wav_nm': test['wavelengths_nm'],
                'data': df,
            })
    
    return trials