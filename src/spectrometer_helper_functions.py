import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

SPECTRA_GRAPH_COLORS_OLD = ['red', 'yellowgreen', 'blue', 'indigo']
SPECTRA_GRAPH_COLORS_NEW = ['red', 'yellowgreen', 'green', 'blue']

NO_FILTER_INDEX = 4  # Assuming the 'No Filter' data is at index 4

def process_ratio_corrected_data(df, photosensor_columns, no_filter_index, threshold=1e-6):
    """
    Process photosensor data with ratio correction against a no-filter reference.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing photosensor data
    photosensor_columns : list
        Column indices for filtered photosensors
    no_filter_index : int
        Column index for no-filter reference sensor
    threshold : float, optional
        Minimum threshold for no-filter data to avoid division issues (default: 1e-3)
    
    Returns
    -------
    pd.DataFrame
        Processed DataFrame with ratio-corrected, normalized data
    """

    # Extract data
    index = df.index
    photosensor_data = df.iloc[:, photosensor_columns].to_numpy(dtype=float).copy()
    no_filter_photosensor_data = df.iloc[:, no_filter_index].to_numpy(dtype=float).copy()
    
    # Normalize no-filter reference
    peak_idx = np.argmax(no_filter_photosensor_data)  # Call this the "peak"; normalize based on this.
    no_filter_photosensor_data /= no_filter_photosensor_data[peak_idx]
    
    # Normalize and ratio-correct filtered sensors
    for i in range(photosensor_data.shape[1]):
        photosensor_data[:, i] /= photosensor_data[peak_idx, i]
        photosensor_data[:, i] = np.divide(
            photosensor_data[:, i],
            no_filter_photosensor_data,
            out=np.zeros_like(photosensor_data[:, i]),
            where=no_filter_photosensor_data >= threshold  # thresholding so that we don't divide by basically zero (below noise floor).
        )
    
    # Create new DataFrame with processed data
    processed_df = pd.DataFrame(
        photosensor_data,
        index=index,
        columns=df.columns[photosensor_columns].tolist()
    )
    
    return processed_df, peak_idx


def plot_ratio_corrected(
    dfs,
    line_labels,
    marked_indices=None,
    marked_indices_label = "Peak",
    columns=None,
    color_list=['red', 'yellowgreen', 'blue', 'indigo'],
    title=None,
    yscale=None,
    trial_names=None,
    sharey=True,
):
    """
    Visualize ratio-corrected photosensor data across multiple trials.
    
    Parameters
    ----------
    dfs : pd.DataFrame or list of pd.DataFrame
        Processed dataframe(s) to visualize
    marked_indices : int or list of int, optional
        Index/indices of peak points (or any other baseline points) to highlight
    columns : list, optional
        Column indices to plot (default: all columns)
    color_list : list, optional
        Colors for each line
    title : str, optional
        Figure title
    yscale : str, optional
        Y-axis scale ('log', 'linear', etc.)
    trial_names : list, optional
        Names for each trial (y-axis labels)
    """
    # Allow single DataFrame
    if not isinstance(dfs, (list, tuple)):
        dfs = [dfs]
    n_trials = len(dfs)
    
    # Allow single peak index
    if marked_indices is not None and not isinstance(marked_indices, (list, tuple)):
        marked_indices = [marked_indices] * n_trials
    
    # Default to all columns if not specified
    if columns is None:
        columns = list(range(len(dfs[0].columns)))
    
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
        figsize=(10, 2 * n_trials),
        sharey=sharey,
        sharex=True
    )
    if n_trials == 1:
        axes = [axes]
    
    # Plot data for each trial
    for trial_idx, (df, ax, trial_name) in enumerate(zip(dfs, axes, trial_names)):
        # Plot colored columns
        for color, col in zip(color_list, columns):
            data = df.iloc[:, col]
            ax.plot(df.index, data, color=color, alpha=0.8, linestyle=':')
            ax.scatter(df.index, data, color=color, s=10, alpha=0.6)
            
            # Mark peak if provided
            if marked_indices is not None:
                marked_idx = marked_indices[trial_idx]
                marked_time = df.index[marked_idx]
                marked_value = data.iloc[marked_idx]
                ax.scatter(marked_time, marked_value, color=color, s=100, 
                          marker='*', edgecolors='black', linewidths=1.5, zorder=5)
                ax.annotate(marked_indices_label, xy=(marked_time, marked_value), 
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=8, color=color, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                    edgecolor=color, alpha=0.7))

        ax.set_ylabel(trial_name)
        if yscale:
            ax.set_yscale(yscale)
        ax.grid(True)
    
    axes[-1].set_xlabel("Time (s)")
    
    # Global y-label
    fig.text(
        0.04, 0.5,
        'Ratio-Corrected Normalized Illuminance',
        va='center',
        rotation='vertical'
    )
    
    if title:
        fig.suptitle(title)
    
    # Single legend (top subplot) using LINE_LABELS
    handles, labels = axes[0].get_legend_handles_labels()
    legend_labels = line_labels[:len(columns)]
    axes[0].legend(handles[:len(legend_labels)], legend_labels, loc='upper right')
    
    plt.tight_layout(rect=[0.05, 0.03, 1, 0.95])
    plt.show()

# def find_alignment_offset(trial, alignment_type, no_filter_index, eps=1e-6):
#     no_filter_data = trial.iloc[:, no_filter_index].to_numpy(dtype=float)
#     if alignment_type == 'peak':
#         peak_idx = np.argmax(no_filter_data)
#         peak_time = trial.index[peak_idx]
#         offset = - peak_time
#     elif alignment_type == 'first_nonzero':
#         first_nz_idx = np.where(no_filter_data > eps)[0][0]
#         first_nz_time = trial.index[first_nz_idx]
#         offset = - first_nz_time
#     elif alignment_type == 'last_nonzero':
#         last_nz_idx = np.where(no_filter_data > eps)[0][-1]
#         last_nz_time = trial.index[last_nz_idx]
#         offset = - last_nz_time
#     else:
#         raise ValueError("Invalid alignment_type")
    
#     return offset


def plot_aligned_ratio_corrected(
    ratio_corrected_dfs,
    colors,
    columns,
    axis_names,
    alignment_offsets=None,
    alignment_type_label=None,
    eps=1e-6,
    title=None,
    sharey=True,
):

    fig, axs = plt.subplots(
        len(columns),
        1,
        figsize=(10, 3 * len(columns)),
        sharex=True,
        sharey=sharey,
    )
    # ensure axs is iterable
    if len(columns) == 1:
        axs = [axs]

    if alignment_offsets is None:
        alignment_offsets = [0 for _ in ratio_corrected_dfs]

    for rc_df, offset in zip(ratio_corrected_dfs, alignment_offsets):
        # Plot each column
        for ax, color, col in zip(axs, colors, columns):
            data = rc_df.iloc[:, col]
            ax.plot(rc_df.index + offset, data, color=color, alpha=0.5, linestyle=':')
            ax.scatter(rc_df.index + offset, data, color=color, s=5)
            ax.set_ylabel(axis_names[col])
            ax.grid(True)

    axs[-1].set_xlabel(f"Time since {alignment_type_label} (s)")
    if title:
        fig.suptitle(title)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    return fig, axs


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

def visualize_spectra_flash_data(
    dfs,
    line_labels,
    color_list,
    columns,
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
    custom_figsize = None,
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
        figsize=(10, 3 * n_trials) if not custom_figsize else custom_figsize,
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
            'Normalized Illuminance' if normalize else 'Illuminance (lux)',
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

def load_spectrometer_trials(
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
