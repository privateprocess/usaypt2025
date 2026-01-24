import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np
import pandas as pd
import scipy.constants as const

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

def load_trial(
        csv_path, 
        normalize_origin=True,
        normalize_background=True,
        index_col="Latest: Time (s)", 
        voltage_column='Latest: Potential (V)', 
        voltage_threshold=1.5,
        chop_range=[-0.05, 0.10],
        rolling_ball_size=5,
    ):
    trials = []

    def find_drop_time(df, voltage_column, voltage_threshold, rolling_ball_size):
        v = df[voltage_column].to_numpy()
        t = df.index.to_numpy()

        # Smooth voltage
        v_smooth = (
            pd.Series(v)
            .rolling(rolling_ball_size, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )

        above = v_smooth > voltage_threshold
        crosses_down = above[:-1] & ~above[1:]

        if not np.any(crosses_down):
            raise ValueError("No voltage drop found below threshold.")

        # First major drop
        drop_idx = np.where(crosses_down)[0][0]
        return t[drop_idx]

    df = pd.read_csv(csv_path, index_col=index_col)
    if normalize_background:
        # Normalize luminosity by background
        for column in df.columns:
            df[column] -= df[column].min()
    if normalize_origin:
        # Normalize time by voltage drop
        drop_time = find_drop_time(
            df,
            voltage_column,
            voltage_threshold,
            rolling_ball_size
        )

        df.index = df.index - drop_time

        # Chop data to specified range
        df = df[(df.index >= chop_range[0]) & (df.index <= chop_range[1])]

    return df

