"""
sp_ratio_future_timeseries.py
Northeast-region water-year S/P ratio (snow / total precip), 1980-2100, under
three SSP scenarios: bold ensemble-mean line per scenario, thin per-model lines
for spread. There is no observed S/P dataset, so the historical line is the
GCM/WBM-driven ensemble (not observations) and bridges into the future runs.

Water year = Oct-Sep, labeled by ending year. Totals are summed first, then
ratioed (snow sum / precip sum); only years with all 12 months are kept.
"""

import os
import glob
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import geopandas as gpd
import regionmask

MODEL_DIR_HIST = "/net/nfs/echo/ankaa/LOCA2-WBM_output/LOCA2-WBM_historical"
MODEL_DIR_FUT = "/net/nfs/echo/ankaa/LOCA2-WBM_output/LOCA2-WBM_future"
OUTPUT_DIR = os.path.expanduser("~/LOCA2-WBM_code/northeast_snowmelt_runoff_trends/outputs")
SHAPEFILE_PATH = os.path.expanduser(
    "~/LOCA2-WBM_code/shapefiles/states/cb_2025_us_state_5m.shp")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# poster text sizes (points) and line widths
FONT_TITLE = 24
FONT_AXIS_LABEL = 22
FONT_TICK = 20
FONT_LEGEND = 15
FONT_ERA = 19

LW_ENSEMBLE_HIST = 4.0
LW_ENSEMBLE_FUT = 3.5
LW_MODEL = 0.9

plt.rcParams.update({
    'axes.linewidth': 1.8,
    'xtick.major.width': 1.8,
    'ytick.major.width': 1.8,
    'xtick.major.size': 8,
    'ytick.major.size': 8,
})

nca_ne_states = ['ME', 'NH', 'VT', 'MA', 'RI',
                 'CT', 'NY', 'NJ', 'PA', 'DE', 'MD', 'WV']
states_gdf = gpd.read_file(SHAPEFILE_PATH)
northeast_gdf = states_gdf[states_gdf['STUSPS'].isin(nca_ne_states)]

VAR_PRECIP = "precip"
VAR_SNOW = "snowFall"

scenarios = {
    'ssp245': {'label': 'SSP2-4.5 (Middle of the Road)', 'color': 'darkorange'},
    'ssp370': {'label': 'SSP3-7.0 (Regional Rivalry)', 'color': 'purple'},
    'ssp585': {'label': 'SSP5-8.5 (Fossil-fueled Development)', 'color': 'crimson'}
}

HIST_COLOR = 'black'


def model_water_year_sp_ratio(folder, ne_gdf):
    """One model's Northeast-averaged water-year S/P ratio.
    Returns (years, ratio) or None if precip/snowFall output is missing."""
    precip_pattern = os.path.join(folder, "monthly", VAR_PRECIP, "wbm_*.nc")
    snow_pattern = os.path.join(folder, "monthly", VAR_SNOW, "wbm_*.nc")

    if not glob.glob(precip_pattern) or not glob.glob(snow_pattern):
        return None

    with xr.open_mfdataset(precip_pattern, combine='by_coords', data_vars='all') as precip_ds, \
         xr.open_mfdataset(snow_pattern, combine='by_coords', data_vars='all') as snow_ds:

        p_mask = regionmask.mask_3D_geopandas(
            ne_gdf, precip_ds['lon'], precip_ds['lat']).any(dim='region')
        s_mask = regionmask.mask_3D_geopandas(
            ne_gdf, snow_ds['lon'], snow_ds['lat']).any(dim='region')

        # mm/day rate -> approximate monthly total (same *30.5 as the temp/precip script)
        precip_spatial = precip_ds[VAR_PRECIP].where(p_mask).mean(dim=['lat', 'lon']) * 30.5
        snow_spatial = snow_ds[VAR_SNOW].where(s_mask).mean(dim=['lat', 'lon']) * 30.5

        # YS-OCT bins starting Oct of year X = water year X+1.
        # precip_counts is loaded first: dask can't boolean-index with a lazy mask.
        precip_counts = precip_spatial.resample(time='YS-OCT').count().load()
        precip_wy = precip_spatial.resample(time='YS-OCT').sum()
        snow_wy = snow_spatial.resample(time='YS-OCT').sum()

        complete = (precip_counts == 12)
        precip_wy = precip_wy.where(complete, drop=True).load()
        snow_wy = snow_wy.where(complete, drop=True).load()

        if precip_wy.sizes.get('time', 0) == 0:
            return None

        ratio = snow_wy / precip_wy.where(precip_wy > 0)
        years = precip_wy['time'].dt.year.values + 1
        return years, ratio.values


def ensemble_series(folders, ne_gdf, tag=""):
    """Per-model series (dict of pd.Series) and their ensemble mean."""
    per_model = {}
    for folder in folders:
        name = os.path.basename(folder).split('_')[0]
        try:
            result = model_water_year_sp_ratio(folder, ne_gdf)
            if result is None:
                print(f"  Skipping {name} ({tag}): no precip/snowFall monthly output found")
                continue
            years, ratio = result
            per_model[name] = pd.Series(ratio, index=years)
        except Exception as e:
            print(f"  Skipping {name} ({tag}): {e}")

    if not per_model:
        return per_model, pd.Series(dtype=float)

    df = pd.DataFrame(per_model)
    return per_model, df.mean(axis=1, skipna=True)


print("Computing Northeast historical (GCM-driven) ensemble S/P ratio, 1980-2014...")
hist_folders = sorted(glob.glob(os.path.join(MODEL_DIR_HIST, "*_newprcp")))
hist_per_model, hist_ensemble = ensemble_series(hist_folders, northeast_gdf, tag="historical")

fig, ax = plt.subplots(figsize=(14, 7.5))

if not hist_ensemble.empty:
    for name, series in hist_per_model.items():
        ax.plot(series.index, series.values, color=HIST_COLOR,
                linewidth=LW_MODEL, alpha=0.25, zorder=1, label='_nolegend_')
    ax.plot(hist_ensemble.index, hist_ensemble.values, color=HIST_COLOR,
            linewidth=LW_ENSEMBLE_HIST, zorder=3,
            label='Historical Ensemble (GCM-driven)')
    bridge_year = int(hist_ensemble.index[-1])
    bridge_value = float(hist_ensemble.values[-1])
else:
    print("  WARNING: no historical ensemble available -- future lines will not be bridged.")
    bridge_year, bridge_value = None, None

for ssp_key, ssp_info in scenarios.items():
    print(f"Computing Northeast future ensemble S/P ratio for {ssp_key}, 2015-2100...")
    ssp_folders = sorted(glob.glob(os.path.join(MODEL_DIR_FUT, f"*{ssp_key}*_newprcp")))
    if not ssp_folders:
        continue

    per_model, ensemble = ensemble_series(ssp_folders, northeast_gdf, tag=ssp_key)
    if ensemble.empty:
        continue

    for name, series in per_model.items():
        ax.plot(series.index, series.values, color=ssp_info['color'],
                linewidth=LW_MODEL, alpha=0.35, zorder=1, label='_nolegend_')

    years_connected = ensemble.index.values
    values_connected = ensemble.values
    if bridge_year is not None:
        years_connected = np.concatenate([[bridge_year], years_connected])
        values_connected = np.concatenate([[bridge_value], values_connected])

    ax.plot(years_connected, values_connected, color=ssp_info['color'],
            linewidth=LW_ENSEMBLE_FUT, zorder=3, label=ssp_info['label'])

# era shading
ax.axvspan(2015, 2040, color='royalblue', alpha=0.03)
ax.axvspan(2041, 2070, color='darkorange', alpha=0.03)
ax.axvspan(2071, 2100, color='crimson', alpha=0.03)

# no horizontal padding: x-axis runs exactly from first to last data year
ax.margins(x=0)
ax.autoscale_view()
y_lo, y_hi = ax.get_ylim()
y_text_pos = y_lo + (y_hi - y_lo) * 0.97

ax.text(2027, y_text_pos, 'Early-Century\n(2015-2040)', ha='center',
        va='top', fontsize=FONT_ERA, style='italic', color='navy')
ax.text(2055, y_text_pos, 'Mid-Century\n(2041-2070)', ha='center',
        va='top', fontsize=FONT_ERA, style='italic', color='darkgoldenrod')
ax.text(2085, y_text_pos, 'Late-Century\n(2071-2100)', ha='center',
        va='top', fontsize=FONT_ERA, style='italic', color='darkred')

ax.set_ylabel("S/P Ratio (snow / total precip)", fontsize=FONT_AXIS_LABEL)
ax.set_xlabel("Water Year (Oct-Sep, labeled by ending year)", fontsize=FONT_AXIS_LABEL)
ax.set_title(
    "Northeast Region S/P Ratio: Historical Ensemble and Future Projections (1980-2100)",
    fontsize=FONT_TITLE, fontweight='bold', pad=14)
ax.tick_params(axis='both', which='major', labelsize=FONT_TICK)

ax.grid(True, linestyle=':', alpha=0.5)

ax.legend(loc='lower left', framealpha=0.9, fontsize=FONT_LEGEND, handlelength=2.5)
plt.tight_layout()

output_plot = os.path.join(OUTPUT_DIR, "sp_ratio_future_timeseries.png")
plt.savefig(output_plot, dpi=300, bbox_inches='tight')
plt.close()

print(f"Completed plot written to {output_plot}")
