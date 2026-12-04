import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import geopandas as gpd
import regionmask

# paths
LIVNEH_REF = os.path.expanduser("~/LOCA2-WBM_code/livneh_monthly_1980-2013.nc")
MODEL_DIR = "/net/nfs/echo/ankaa/LOCA2-WBM_output/LOCA2-WBM_future"
OUTPUT_DIR = os.path.expanduser("~/LOCA2-WBM_code/plots")
SHAPEFILE_PATH = os.path.expanduser(
    "~/LOCA2-WBM_code/shapefiles/states/cb_2025_us_state_5m.shp")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- poster text sizing (points, at the figure's native 14 in width) ----
FONT_SUPTITLE = 26
FONT_PANEL_TITLE = 24
FONT_AXIS_LABEL = 22
FONT_TICK = 20
FONT_LEGEND = 18
FONT_ERA = 19

# line widths (bumped up so they hold up at poster scale)
LW_OBS = 4.0
LW_ENSEMBLE = 3.5
LW_MODEL = 0.9

plt.rcParams.update({
    'axes.linewidth': 1.8,
    'xtick.major.width': 1.8,
    'ytick.major.width': 1.8,
    'xtick.major.size': 8,
    'ytick.major.size': 8,
})

# region setup
nca_ne_states = ['ME', 'NH', 'VT', 'MA', 'RI',
                 'CT', 'NY', 'NJ', 'PA', 'DE', 'MD', 'WV']
states_gdf = gpd.read_file(SHAPEFILE_PATH)
northeast_gdf = states_gdf[states_gdf['STUSPS'].isin(nca_ne_states)]

# set up 3 scenarios
scenarios = {
    'ssp245': {'label': 'SSP2-4.5 (Middle of the Road)', 'color': 'darkorange'},
    'ssp370': {'label': 'SSP3-7.0 (Regional Rivalry)', 'color': 'purple'},
    'ssp585': {'label': 'SSP5-8.5 (Fossil-fueled Development)', 'color': 'crimson'}
}

# project variable -> (Livneh key, panel title, y-axis label)
var_mapping = {
    'airTmax': ('Tmax', 'Maximum Temperature (Tmax)', 'Temperature (°C)'),
    'airTmin': ('Tmin', 'Minimum Temperature (Tmin)', 'Temperature (°C)'),
    'precip': ('Prec', 'Precipitation', 'Precipitation (mm/month)'),
}

fig, axes = plt.subplots(len(var_mapping), 1, figsize=(14, 20), sharex=True)

for ax, (model_var, (livneh_var, panel_title, unit_label)) in zip(axes, var_mapping.items()):
    print(f"\nProcessing Future Timeseries for {model_var}")

    # process livneh observations
    with xr.open_dataset(LIVNEH_REF) as obs_ds:
        obs_mask = regionmask.mask_3D_geopandas(
            northeast_gdf, obs_ds['lon'], obs_ds['lat']).any(dim='region')
        obs_ts = obs_ds[livneh_var].where(obs_mask).mean(dim=['lat', 'lon'])

        # resample to annual mean to smooth out monthly noise
        obs_annual = obs_ts.resample(time='1YS').mean()

        ax.plot(obs_annual['time'].dt.year, obs_annual.values, color='black',
                linewidth=LW_OBS, label='Livneh Observations (1980-2014)', zorder=4)

        # use last obs point to bridge year gap
        obs_bridge_year = int(obs_annual['time'].dt.year.values[-1])
        obs_bridge_value = float(obs_annual.values[-1])

    # process future ensembles by scenario
    for ssp_key, ssp_info in scenarios.items():

        ssp_folders = sorted(
            glob.glob(os.path.join(MODEL_DIR, f"*{ssp_key}*_newprcp")))

        if not ssp_folders:
            continue

        all_model_series = []

        for folder in ssp_folders:
            model_name = os.path.basename(folder).split('_')[0]
            model_pattern = os.path.join(
                folder, "monthly", model_var, "wbm_*.nc")

            if not glob.glob(model_pattern):
                continue

            try:
                with xr.open_mfdataset(model_pattern, combine='by_coords', data_vars='all') as model_ds:
                    # slice time
                    model_trimmed = model_ds[model_var].sel(
                        time=slice('2015-01-01', '2100-12-31'))

                    # generate spatial mask for model's resolution layout
                    m_mask = regionmask.mask_3D_geopandas(
                        northeast_gdf, model_trimmed['lon'], model_trimmed['lat']).any(dim='region')

                    spatial_mean = model_trimmed.where(
                        m_mask).mean(dim=['lat', 'lon'])

                    if model_var == 'precip':
                        spatial_mean = spatial_mean * 30.5  # convert mm/day rate to monthly total

                    # resample to annual timeline
                    annual_mean = spatial_mean.resample(time='1YS').mean()
                    all_model_series.append((model_name, annual_mean.load()))

            except Exception as e:
                print(
                    f"Skipping future processing for {model_name} ({ssp_key}): {e}")
                continue

        if all_model_series:
            # concatenate individual model arrays
            ensemble_ds = xr.concat(
                [series for _, series in all_model_series], dim='model')
            ensemble_mean = ensemble_ds.mean(dim='model')
            years = ensemble_mean['time'].dt.year

            # prepend obs bridge point to close the gap
            years_connected = np.concatenate([[obs_bridge_year], years])
            mean_connected = np.concatenate(
                [[obs_bridge_value], ensemble_mean.values])

            # thin individual model lines show the cross-model variation
            for model_name, model_series in all_model_series:
                model_years = model_series['time'].dt.year
                model_years_connected = np.concatenate(
                    [[obs_bridge_year], model_years])
                model_values_connected = np.concatenate(
                    [[obs_bridge_value], model_series.values])
                ax.plot(model_years_connected, model_values_connected,
                        color=ssp_info['color'], linewidth=LW_MODEL, alpha=0.35,
                        zorder=1, label='_nolegend_')

            # bold scenario multi-model average trendline
            ax.plot(years_connected, mean_connected,
                    color=ssp_info['color'], linewidth=LW_ENSEMBLE,
                    label=ssp_info['label'], zorder=3)

    # era shading
    ax.axvspan(2015, 2040, color='royalblue', alpha=0.03)
    ax.axvspan(2041, 2070, color='darkorange', alpha=0.03)
    ax.axvspan(2071, 2100, color='crimson', alpha=0.03)

    ax.set_ylabel(unit_label, fontsize=FONT_AXIS_LABEL)
    ax.set_title(panel_title, fontsize=FONT_PANEL_TITLE,
                 fontweight='bold', loc='left', pad=10)
    ax.tick_params(axis='both', which='major', labelsize=FONT_TICK)
    ax.grid(True, linestyle=':', alpha=0.5)

# era labels on the top panel only (shading carries through all three);
# placed after plotting so the y-limits are final
ax_top = axes[0]
# no horizontal padding: x-axis runs exactly from 1980 to 2100
for a in axes:
    a.margins(x=0)
ax_top.autoscale_view()
y_lo, y_hi = ax_top.get_ylim()
# leave headroom above the data for the era labels
ax_top.set_ylim(y_lo, y_hi + (y_hi - y_lo) * 0.18)
y_lo, y_hi = ax_top.get_ylim()
y_text_pos = y_lo + (y_hi - y_lo) * 0.98

ax_top.text(2027, y_text_pos, 'Early-Century\n(2015-2040)', ha='center',
            va='top', fontsize=FONT_ERA, style='italic', color='navy')
ax_top.text(2055, y_text_pos, 'Mid-Century\n(2041-2070)', ha='center',
            va='top', fontsize=FONT_ERA, style='italic', color='darkgoldenrod')
ax_top.text(2085, y_text_pos, 'Late-Century\n(2071-2100)', ha='center',
            va='top', fontsize=FONT_ERA, style='italic', color='darkred')

axes[-1].set_xlabel("Year", fontsize=FONT_AXIS_LABEL)

fig.suptitle("Northeast Region Future Projections (2015-2100)",
             fontsize=FONT_SUPTITLE, fontweight='bold', y=0.998)
# rect reserves a strip at the top for the suptitle so it sits clear of the
# first panel's title
fig.tight_layout(rect=(0, 0, 1, 0.975))

# one shared legend, below the bottom panel (every panel plots the same
# observation + scenario entries, so the top panel's handles represent all)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.0),
           ncol=2, framealpha=0.9, fontsize=FONT_LEGEND, handlelength=2.5)

output_plot = os.path.join(OUTPUT_DIR, "future_timeseries_combined.png")
fig.savefig(output_plot, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Completed plot written to {output_plot}")
