import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np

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
    

def visualize_flash_data(
    df_list,
    column_list=['No Filter', 'Green', 'Red', 'Blue'],
    color_list=['black', 'green', 'red', 'blue'],
    normalize=False,
    titles=None,  # Optional list of titles for each subplot
    yscale=None,
):
    """
    Plot multiple flash dataframes on the same X-axis with separate subplots.

    Parameters
    ----------
    df_list : list of pandas.DataFrame
        Each dataframe should have the same index (time axis).
    column_list : list of str
        The columns to plot from each dataframe.
    color_list : list of str
        Colors corresponding to column_list.
    normalize : bool
        Whether to normalize each curve to its max.
    titles : list of str, optional
        Titles for each subplot.
    yscale : str, optional
        If "log" scale is needed.
    """

    n_dfs = len(df_list)
    fig, axes = plt.subplots(n_dfs, 1, figsize=(10, 4 * n_dfs), sharex=True)

    if n_dfs == 1:
        axes = [axes]

    # Default titles if none provided
    if titles is None:
        titles = [f"Flash {i+1}" for i in range(n_dfs)]

    for ax, df, title in zip(axes, df_list, titles):
        for idx, column in enumerate(column_list):
            data = df[column]
            if normalize:
                data = data / np.max(data)
            ax.scatter(df.index, data, color=color_list[idx], s=10)
            ax.plot(df.index, data, color=color_list[idx], linestyle='-', alpha=0.6)
        ax.legend()
        ax.set_ylabel("Normalized Intensity" if normalize else "Intensity")
        ax.set_title(title)

        if yscale:
            ax.set_yscale(yscale)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
