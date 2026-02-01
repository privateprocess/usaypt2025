import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.constants as const
import scipy.optimize as optimize
from tqdm import tqdm

CIE_PHOTOPIC = pd.read_csv("data/CIE_sle_Photopic.csv", names=["Wavelength (nm)", "Response"], index_col="Wavelength (nm)")

# This assumes the flashbulb is a perfect blackbody radiator, and a sphere the size of the bulb.
# In actuality, I think we should use the surface area of the filament, but I don't have that data.
def calculate_bulb_spectral_flux(wavs_nm, T, bulb_radius): # in W/m^2/m
    c = const.c  # m/s
    h = const.h  # J*s
    k = const.k  # J/K
    wav_m = wavs_nm * 1e-9  # Convert nm to m
    spectral_radiance = ( 2.0 * h * c**2 ) / ( (wav_m**5) * (np.exp(h*c/(wav_m*k*T)) - 1.0) )  # Spectral Radiance in W/sr/m^2/m
    # spectral_irradiance = spectral_radiance * np.pi * 1e-9  # in W/m^2/nm
    spectral_radiant_flux = spectral_radiance * (4*np.pi * bulb_radius**2)  # in W/m

    return spectral_radiant_flux

def calculate_illuminance(wavs_nm, spectral_radiant_flux, filter_response, distance): ## in lux
    ## Finite sum approximation of integral
    photopic_response = np.interp(wavs_nm, CIE_PHOTOPIC.index, CIE_PHOTOPIC['Response']) ## interpolated to match filter wavelengths
    
    spectral_irradiance = spectral_radiant_flux / (4 * np.pi * distance**2) * 1e-9  # in W/m^2/nm
    Y = (spectral_irradiance * filter_response ) * photopic_response # in lm/m^2/nm
    X = wavs_nm
    illuminance = np.trapezoid(Y, X) * 683.002  # in lm/m^2
    return illuminance

## Curve Fitting
def fit_flash_data(flash, filters_df, column_indicies, bulb_radius, weights=None, distance=1.0, shgo_bounds=(273, 10000), shgo_n=1000):
    def fit(wavs_nm, filter_list, data, weights, bulb_radius, shgo_bounds, shgo_n, distance):
        if weights is None:
            weights = np.ones(len(data))
        
        def mean_squared_error(ground_truth, prediction, weights):
            return np.sum((ground_truth - prediction)**2 * weights) / np.sum(weights)
        
        def objective(T, filter_list, data, weights, bulb_radius):
            planck = calculate_bulb_spectral_flux(wavs_nm, T, bulb_radius)
            illuminance = np.array(
                [calculate_illuminance(wavs_nm, planck, f_j, distance) for f_j in filter_list]
            )
            return mean_squared_error(data, illuminance, weights)

        #res = optimize.minimize(objective, x0=x0, args=(filter_list, data, weights), method='BFGS', tol=1e-12, maxiter=2000)
        res = optimize.shgo(objective, bounds=[shgo_bounds], args=(filter_list, data, weights, bulb_radius), n=shgo_n)
        return res.x[0]

    # fitted temperature
    fitted_Ts = []
    for idx, row in tqdm(flash.iterrows(), total=flash.shape[0]):
        data = row.iloc[column_indicies].to_numpy(dtype=float)
        fitted_T = fit(
            filters_df.index,
            filters_df.iloc[:, column_indicies].values.T,
            data,
            weights,
            bulb_radius,
            shgo_bounds,
            shgo_n,
            distance
        )
        fitted_Ts.append(fitted_T)
    
    return np.array(fitted_Ts)

def visualize_flash_data(
    df_list,
    column_list,
    color_list,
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
    fig, axes = plt.subplots(n_dfs, 1, figsize=(10, 3 * n_dfs), sharex=True)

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
        ax.set_ylabel("Normalized Illuminance" if normalize else "Illuminance (lux)")
        ax.set_title(title)

        if yscale:
            ax.set_yscale(yscale)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

# Visualize results
def visualize_fit(
    flash, fitted_Ts, filters_df, column_indicies, color_names,
    distance, bulb_type, bulb_radius, logscale=False, xrange=(-0.04, 0.1)
):
    # Share x-axis
    fig, axs = plt.subplots(2, 1, figsize=(12, 12), sharex=True)

    # Get wavelengths and filter responses
    wavs_nm = filters_df.index.values
    filter_list = filters_df.iloc[:, column_indicies].values.T
    filter_names = flash.columns[column_indicies].tolist()

    # ----- Fitted Temperatures -----
    axs[0].plot(flash.index, fitted_Ts, 'o', color='orange')
    axs[0].set_ylabel("Fitted Temperature (K)")
    axs[0].set_title(
        f"Fitted Temperature Over Time for {bulb_type} Bulb "
        f"(Peak: {np.max(fitted_Ts):.2f} K)"
    )

    # ----- Fitted Illuminance -----
    for name, f, color in zip(filter_names, filter_list, color_names):
        predicted_illuminance = []
        for T in fitted_Ts:
            planck = calculate_bulb_spectral_flux(wavs_nm, T, bulb_radius)
            illum = calculate_illuminance(wavs_nm, planck, f, distance)
            predicted_illuminance.append(illum)

        axs[1].plot(
            flash.index, flash[name],
            label=f"Measured {name} Illuminance (lux)",
            color=color
        )
        axs[1].plot(
            flash.index, predicted_illuminance,
            label=f"Predicted {name} Illuminance (lux)",
            color=color, linestyle='--'
        )

    # ----- Printing ----
    if 'No Filter' in flash.columns:
        total_light_output = np.trapezoid(
             flash['No Filter'] * (4 * np.pi * distance**2),
             flash.index, # time in seconds
          )
        print(f"Measured Luminous Energy (lumen seconds): {round(total_light_output)}")
    

    # ----- Shared X axis limits -----
    axs[1].set_xlim(xrange)

    # Only bottom plot gets x-label when sharing x
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Illuminance (lux)")
    axs[1].set_title("Illuminance Over Time")
    axs[1].legend(loc='upper right')

    if logscale:
        axs[1].set_yscale('log')

    plt.suptitle(f"Fit Visualization for {bulb_type} Bulb")
    plt.tight_layout()
    plt.show()