import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np
import pandas as pd

SPECTRA_GRAPH_COLORS = ['red', 'yellowgreen', 'blue', 'indigo']
SPECTRA_SENSOR_COLUMNS = [0, 1, 2, 3]
NO_FILTER_INDEX = 4  # Assuming the 'No Filter' data is at index 4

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

    for test in config['tests']:
        if bulb_type.upper() != test['bulb_type'].upper():
            continue
        if success_only and not test['success']:
            continue

        df = pd.read_csv(f"{folderpath}/{test['filename']}", index_col=index_col)

        if normalize:
            # Normalize luminosity by background
            for column in df.columns:
                df[column] -= df[column].min()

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

        trials.append({
            'wav_nm': test['wavelengths_nm'],
            'data': df,
        })

    return trials




## Old visualization function (single trial)
# def visualize_flash_data(
#     df,
#     line_labels,
#     columns=[0, 1, 2, 3],
#     color_list=['red', 'green', 'blue', 'indigo'],
#     normalize=False,
#     title=None,
#     yscale=None,
# ):
#     fig, ax = plt.subplots(figsize=(10, 6))
#     for color, col, label in zip(color_list, columns, line_labels):
#         data = df.iloc[:, col]
#         if normalize:
#             data = data / np.max(data)
#         ax.scatter(df.index, data, color=color, label=label, s=10)
#         ax.plot(df.index, data, color=color, linestyle='-', alpha=0.6)
    
#     ax.set_xlabel('Time (s)')
#     ax.set_ylabel('Normalized Intensity' if normalize else 'Intensity (lux)')
#     if title:
#         ax.set_title(title)
#     if yscale:
#         ax.set_yscale(yscale)
#     plt.legend()
#     plt.grid()
#     plt.show()

def visualize_flash_data(
    dfs,
    line_labels,
    columns=SPECTRA_SENSOR_COLUMNS,
    color_list=SPECTRA_GRAPH_COLORS,
    normalize=False,
    title=None,
    yscale=None,
    sharex=True,
    sharey=True,
    custom_y_label=None,
    trial_names=None,
    show_no_filter=False,
    no_filter_index=NO_FILTER_INDEX,
    no_filter_color='black',
):
    # Allow single DataFrame
    if not isinstance(dfs, (list, tuple)):
        dfs = [dfs]
    n_trials = len(dfs)
    
    # Validate / generate trial names
    if trial_names is None:
        trial_names = [f"Trial {i}" for i in range(n_trials)]
    else:
        if len(trial_names) != n_trials:
            raise ValueError("Length of trial_names must match number of trials")
    
    # Create subplots
    fig, axes = plt.subplots(
        n_trials,
        1,
        figsize=(10, 3 * n_trials),
        sharey=sharey,
        sharex=sharex,
    )
    if n_trials == 1:
        axes = [axes]
    
    # Plot data for each trial
    for df, ax, trial_name in zip(dfs, axes, trial_names):
        # Plot colored columns
        for color, col, label in zip(color_list, columns, line_labels):
            data = df.iloc[:, col].to_numpy()
            if normalize:
                data = data / np.max(data)
            ax.plot(df.index, data, color=color, alpha=0.8, label=label)
            ax.scatter(df.index, data, color=color, s=10, alpha=0.6)
        
        # Include no-filter data if requested
        if show_no_filter:
            no_filter_data = df.iloc[:, no_filter_index].to_numpy()
            if normalize:
                no_filter_data = no_filter_data / np.max(no_filter_data)
            
            ax.plot(df.index, no_filter_data, color=no_filter_color, alpha=0.8, label='No Filter')
            ax.scatter(df.index, no_filter_data, color=no_filter_color, s=10, alpha=0.6)
        
        ax.set_ylabel(trial_name)
        if yscale:
            ax.set_yscale(yscale)
        ax.grid(True)
    
    axes[-1].set_xlabel("Time (s)")
    if custom_y_label:
        fig.text(
            0.04, 0.5,
            custom_y_label,
            va='center',
            rotation='vertical'
        )
    else:
        fig.text(
            0.04, 0.5,
            'Normalized Intensity' if normalize else 'Intensity (lux)',
            va='center',
            rotation='vertical'
        )
    
    if title:
        fig.suptitle(title)
    
    # Single legend (top subplot)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_labels = line_labels.copy()
    if not show_no_filter:
        legend_labels = legend_labels[:len(columns)]
    axes[0].legend(handles[:len(legend_labels)], legend_labels, loc='upper right')
    
    plt.tight_layout(rect=[0.05, 0.03, 1, 0.95])
    plt.show()

    return