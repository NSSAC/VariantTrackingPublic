#!/usr/bin/env python3
# coding: utf-8

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import matplotlib.cm as mplcm
import matplotlib.colors as colors
import re
from scipy.signal import savgol_filter
from math import floor
from sklearn.linear_model import LogisticRegression
from pathlib import Path
from pango_aliasor.aliasor import Aliasor
from functools import cache
import typer
typer.main.get_command_name = lambda name: name # override click changing underscores to dashes
from typing_extensions import Annotated
import json
from dateutil import parser
from datetime import date

from variant_list_optimizer import select_variant_list
from variant_list_optimizer.make_graph import _resolve_parent

app = typer.Typer()

APPS_DIR = Path('/scif/apps') if Path('/scif/apps').exists() else Path(__file__).resolve().parents[2]
DEFAULT_ST_LOOKUP = str(APPS_DIR / 'State_ST_fips.csv')
DEFAULT_US_GRID = str(APPS_DIR / 'us_subplot_grid.csv')
DEFAULT_HHS_GRID = str(APPS_DIR / 'hhs_subplot_grid.csv')
DEFAULT_INDIR = '/scif/data/VTP_pull' if Path('/scif/data').exists() else './data'
DEFAULT_OUTDIR = '/scif/data/VTP_plot_variant' if Path('/scif/data').exists() else './output'

"""
CONFIG PARAMS
"""

focus_name = "Omicron"
focus_names = ["BA.2.86","JN.1","JN.1.13","JN.1.18","KP.2","KP.2.3","KP.3","KP.3.1","LB.1","LP.1","XEC"]

combined_names = (
    'B.1.1.529',
    'B.1.1.7',
    'B.1.617',
    'B.1.621',
    'P.1',
    'XBB',
    )

all_names = (
    'B.1.1.7',
    'BA.1',
    'BA.2',
    'BA.2.12.1',
    'BA.4',
    'BA.4.6',
    'BA.5',
    'BA.2.75',
    'BF.7',
    'B.1.1.529',
    'B.1.617',
    'BQ.1',
    'BN.1',
    'XBB.1.16',
    'XBB.1.5',
    'XBB.1.9',
    'XBB',
    'BA.2.86',
    'JN.1',
    'JN.1.13',
    )


def load_aliasor(alias_file: Path | None = None) -> Aliasor:
    """Load Aliasor from cached local alias_key.json if available, else online default."""
    if alias_file is not None and alias_file.exists() and alias_file.stat().st_size > 0:
        return Aliasor(str(alias_file))
    return Aliasor()


class _SingleClassConstantModel:
    """Fallback predictor when only a single variant class is observed in a state slice."""

    def __init__(self, only_class: str):
        self.classes_ = np.array([only_class])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.ones((len(X), 1), dtype=float)


def get_state_variants(state, data_orig, rolling=False, normalize=True):

    data = data_orig.copy().loc[state]
    samples = data.sum(axis=1)

    # For national US series, trim noisy ultra-low-count submission-lag tail days
    # adaptively (10% of recent 90-day median, rather than a hardcoded 2021 >200 threshold)
    if state in ["US", "USA"] and len(samples) > 0:
        recent_nonzero = samples[samples > 0].tail(90)
        if len(recent_nonzero) > 0:
            min_us_samples = max(5.0, 0.10 * float(recent_nonzero.median()))
            if (samples >= min_us_samples).any():
                keep_mask = samples >= min_us_samples
                data = data.loc[keep_mask]
                samples = samples.loc[keep_mask]

    if rolling:
        data = data.rolling(7, min_periods=1).mean()
    else:
        n_rows = len(data)
        if n_rows >= 5:
            win = min(31, n_rows if n_rows % 2 == 1 else n_rows - 1)
            data = data.apply(lambda col: savgol_filter(col, win, 1), axis=0)
        elif n_rows >= 1:
            data = data.rolling(max(1, n_rows), min_periods=1).mean()

    data = data.where(data > 0, other=0)
    data.other = data.other.replace(0, 0.001)
    if normalize and len(data) > 0:
        data = data.divide(data.sum(axis=1), axis=0)
    data["samples"] = samples
    data["days"] = (data.index - data.index.min()).days if len(data) > 0 else 0

    return data

def train_state_prevalence_model(data):
    long_data = data.melt(id_vars=["days", "samples"], var_name="variant", value_name="value")
    long_data.samples = long_data.samples * 100 #So small numbers are still considered
    long_data.samples = long_data.samples * long_data.value
    long_data.samples = long_data.samples.apply(lambda row: floor(row)).replace(0, np.nan)
    long_data = long_data.dropna().sort_values("days").drop(columns=["value"])

    unique_classes = long_data["variant"].unique()
    if len(unique_classes) == 0:
        fallback_col = "other" if "other" in data.columns else [c for c in data.columns if c not in ["days", "samples"]][0]
        return _SingleClassConstantModel(fallback_col)
    if len(unique_classes) == 1:
        return _SingleClassConstantModel(str(unique_classes[0]))

    model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=42)
    model.fit(long_data.days.to_numpy().reshape(-1,1), long_data.variant, sample_weight=long_data.samples)

    return model

def predict_variants(state, data_orig, start_at, num_days_out=60, rolling=False, variants = [],):

    data = get_state_variants(state, data_orig, rolling=rolling)
    if variants:
        keep_vars = list(variants) + ["samples", "days"]
        non_var_cols = [c for c in data.columns if c not in keep_vars]
        data["other"] = data[non_var_cols].sum(axis=1)
        data = data[list(variants) + ["other", "samples", "days"]]
    data = data.loc[start_at:].copy()
    if data.empty:
        raise ValueError(f"No sequence observations for state={state} on or after {start_at}")
    data["days"] = (data.index - data.index.min()).days

    variant_names = [c for c in data.columns if c not in ["samples", "days"]]
    model = train_state_prevalence_model(data)
    num_days = int((data.index.max() - data.index.min()).days) + num_days_out + 1

    x_pred = np.arange(0, num_days).reshape(-1, 1)
    preds = model.predict_proba(x_pred)
    preds = pd.DataFrame(preds, columns=model.classes_)
    preds.index = pd.date_range(start=data.index.min(), periods=num_days, freq="D")
    for column in set(variant_names) - set(preds.columns):
        preds[column] = 0.0
    preds = preds[variant_names]

    return preds, data[["samples"]]

def plot_variant_predictions(state, ax, data_orig, num_days_out=60, stackplot=True, rolling=False, start_at = None, outdir="output"):

    if start_at is None:
        start_at = pd.to_datetime("now", utc=False) - np.timedelta64(26, "W")

    variants, samples = predict_variants(state, data_orig, start_at, num_days_out=num_days_out, rolling=rolling)

    last_gt = (variants.index.max() - np.timedelta64(num_days_out, "D"))
    past_variants = variants.loc[:last_gt]
    future_variants = variants.loc[last_gt + np.timedelta64(1, "D"):]
    if stackplot:
        ax.set_prop_cycle(color=get_color_map("gist_rainbow", past_variants.shape[1]))
        ax.stackplot(past_variants.index, past_variants.T, labels=past_variants.columns)
        ax.set_prop_cycle(color=get_color_map("gist_rainbow", past_variants.shape[1]))

        ax.stackplot(future_variants.index, future_variants.T, labels=[], alpha=0.5)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="upper left")
        lines = handles
    else:
        ax.set_prop_cycle(color=get_color_map("tab20b", past_variants.shape[1]))
        lines = ax.plot(past_variants.index, past_variants, linewidth=4)
        ax.set_prop_cycle(color=get_color_map("tab20b", past_variants.shape[1]))

        ax.plot(future_variants.index, future_variants, linewidth=4)
        ax.legend(lines[::-1], past_variants.columns[::-1], loc="upper left")

    ax.axvline(variants.index.max() - np.timedelta64(num_days_out, "D"), color="k", linestyle="--", linewidth=2)
    ax.set_ylim(0,1)
    if variants.index.min() < variants.index.max():
        ax.set_xlim(variants.index.min(), variants.index.max())
    above_5 = ""

    return lines, past_variants.columns, samples, above_5, variants

def plot_state_variants(state, ax, data_orig, rolling=False, normalize=True, stackplot=True, start_at="2021-01-01", variant_names = None):

    if variant_names is not None:
        variant_names = list(variant_names)
        data = data_orig[variant_names].copy()
    else:
        data = data_orig.copy()
        variant_names = data.columns

    data = get_state_variants(state, data, rolling=rolling, normalize=normalize)
    data = data.loc[start_at:]
    data = data.drop(columns=["samples", "days"])
    if data.empty:
        raise ValueError(f"No sequence observations for state={state} on or after {start_at}")

    if stackplot:
        ax.set_prop_cycle(color=get_color_map("tab20", data.shape[1]))
        ax.stackplot(data.index, data.T, labels=data.columns)
    else:
        ax.set_prop_cycle(color=get_color_map("tab20", data.shape[1]))
        data.plot(ax=ax, linewidth=4)

    ax.legend(loc="upper left")

    ax.set_ylim(0,1)
    if data.index.min() < data.index.max():
        ax.set_xlim(data.index.min(), data.index.max())

def get_color_map(name, number):
    cm = plt.get_cmap(name)
    cNorm  = colors.Normalize(vmin=0, vmax=number)
    scalarMap = mplcm.ScalarMappable(norm=cNorm, cmap=cm)
    tab_variant_colors = [scalarMap.to_rgba(i) for i in range(number)]
    return tab_variant_colors

def get_us_grid(data_path=DEFAULT_US_GRID):
    # state_hhs = pd.read_csv(data_path,usecols=[0,1,2,3],names=['sFIPS','HHS','state','StateName'],dtype=str)
    # state_hhs['HHS'] = state_hhs.HHS.apply(lambda x: 'HHS Region {}'.format(x))
    return pd.read_csv(str(data_path))

def plot_gt(stackplot, rolling, data, name, us_states = ['VA','US'], start_at = None,
            st_lookup_csv=DEFAULT_ST_LOOKUP,
            us_subplot_grid_csv=DEFAULT_US_GRID,
            hhs_supplot_grid_csv=DEFAULT_HHS_GRID, plot_dir="output"):

    plot_dir_path = Path(plot_dir)

    state_to_stfips, _, _,_ = proc_state_lookup(st_lookup_csv)

    rolling_str = "rolling" if rolling else "savgol"
    stackplot_str = "stackplot" if stackplot else "lines"
    stackplot_str = rolling_str + "_" + stackplot_str

    if start_at:
        print("Plotting GT",start_at)
    else:
        start_at = pd.to_datetime("now", utc=False) - np.timedelta64(26, "W")

    if name in ["Combined", "All"]:
        start_at = "2021-01-01"
    # else:
    #     #start_at = pd.to_datetime("now") - np.timedelta64(5, "M")
    #     start_at = pd.to_datetime("now", utc=False) - np.timedelta64(26, "W")


    ###  Plotting Loop
    for us_state in us_states:
        if us_state == 'US_GRID':

            us_df = get_us_grid(us_subplot_grid_csv)
            fig = plt.figure(figsize=(54,36))
            gs = fig.add_gridspec(8,12)

            us_ax = fig.add_subplot(gs[0:2, 7:9])
            plot_state_variants("US", us_ax, data, stackplot=stackplot, rolling=rolling, start_at=start_at)
            us_ax.set_title("United States", fontsize=30)
            us_ax.set_ylabel("Prevalence", fontsize=24)
            us_ax.set_ylim(0,1.05)
            h1, l1 = us_ax.get_legend_handles_labels()
            us_ax.get_legend().remove()

            for r in range(8):
                for c in range(12):
                    mask = (us_df.Row==r)&(us_df.Column==c)

                    if len(us_df[mask])==0: # and not unseen_regions:
                        pass
                    else:
                        ax = fig.add_subplot(gs[r,c])
                        state = us_df[mask]['Name'].values[0]
                        fips = state_to_stfips[state]
                        try:
                            plot_state_variants(fips, ax, data, stackplot=stackplot, rolling=rolling, start_at=start_at)
                        except:
                            ax.set_visible(False)
                            continue
                        ax.set_title(state, fontsize=30)
                        ax.set_ylabel("Prevalence", fontsize=24)
                        ax.set_ylim(0,1.05)
                        h1, l1 = ax.get_legend_handles_labels()
                        ax.get_legend().remove()

            fig.autofmt_xdate()
            # fig.legend(h1[::-1], l1[::-1], bbox_to_anchor=(0.45, 1), fontsize=32)
            fig.legend(h1[::-1], l1[::-1], loc='center left', fontsize=32)

            plt.tight_layout()
            plot_file1_path = plot_dir_path / f"{us_state}_voc_prevalence_proportions_ground_truth_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file1_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()

        ## HHS grid
        elif us_state == 'HHS_GRID':

            ### Load the hhs grid and lookups for getting FIPS by HHS region
            hhs_grid = pd.read_csv(hhs_supplot_grid_csv)
            st_lookup = pd.read_csv(st_lookup_csv,names=['Name','ST','fips'])
            us_subplot = pd.read_csv(us_subplot_grid_csv)
            lookups = us_subplot.merge(st_lookup)

            fig, axes = plt.subplots(3, 4, figsize=(32,24))
            h, l = [], []

            for r in range(3):
                for c in range(4):
                    mask = (hhs_grid.Row==r)&(hhs_grid.Column==c)
                    ax = axes[r,c]
                    try:
                        ## set up mask for region to list of fips
                        hhs_region = hhs_grid[mask]['Name'].values[0]
                        hhs_id = hhs_grid[mask]['HHS'].values[0]
                        hhs_fips = list(set(lookups[lookups.HHS == hhs_id]['fips'].astype(str).str.zfill(2).values))
                        # print(hhs_region,hhs_fips,r,c)

                        ## aggregate and name data for the region currently being plotted
                        hhs_data = data.reset_index()
                        hhs_data = hhs_data[hhs_data.fips.isin(hhs_fips)].groupby('date').sum(numeric_only=True)
                        hhs_data.loc[:,'fips'] = hhs_region
                        hhs_data.reset_index(inplace=True)
                        hhs_data.set_index(['fips','date'],inplace=True)

                        plot_state_variants(hhs_region, ax, hhs_data, stackplot=stackplot, rolling=rolling, start_at=start_at)
                        h, l = ax.get_legend_handles_labels()
                        ax.get_legend().remove()
                        ax.set_title(f"{hhs_region}", fontsize=30)
                        ax.set_ylabel("Prevalence", fontsize=24)

                    except:
                        #print("skipping",r,c)
                        ax.set_visible(False)
                        # continue


            fig.autofmt_xdate()
            fig.legend(h, l, bbox_to_anchor=(0.05,.33 ), fontsize=32)
            #fig.legend(loc='lower left', fontsize=32)

            plt.tight_layout()
            plot_file1_path = plot_dir_path / f"{us_state}_voc_prevalence_proportions_ground_truth_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file1_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()



        ### Plot US alone
        elif us_state == 'US':

            fig, ax = plt.subplots(figsize=(10,8))
            plot_state_variants("US", ax, data, stackplot=stackplot, rolling=rolling, start_at=start_at)
            ax.set_title("United States", fontsize=30)
            ax.set_ylabel("Prevalence", fontsize=24)
            ax.set_ylim(0,1.05)
            ax.legend(loc="upper left")
            fig.autofmt_xdate()
            plt.tight_layout()
            plot_file3_path = plot_dir_path / f"US_only_voc_prevalence_proportions_ground_truth_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file3_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()

        ### Plot individual states
        else:
            st_name = state_labels('abbr', us_state, 'name', st_lookup_csv)
            st_fips = state_labels('abbr', us_state, 'fips', st_lookup_csv)


            fig, ax = plt.subplots(figsize=(10,8))
            plot_state_variants(st_fips, ax, data, stackplot=stackplot, rolling=rolling, start_at=start_at)
            ax.set_title(st_name, fontsize=30)
            ax.set_ylabel("Prevalence", fontsize=24)
            ax.set_ylim(0,1.05)
            ax.legend(loc="upper left")
            fig.autofmt_xdate()
            plt.tight_layout()
            plot_file2_path = plot_dir_path / f"{us_state}_only_voc_prevalence_proportions_ground_truth_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file2_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()


def plot_predictions(stackplot, data, name, us_states = ['VA','US'],
                     st_lookup_csv=DEFAULT_ST_LOOKUP,
                     us_subplot_grid_csv=DEFAULT_US_GRID,
                     hhs_supplot_grid_csv=DEFAULT_HHS_GRID,
                     prediction_start=None, plot_dir="output"):

    plot_dir_path = Path(plot_dir)

    state_to_stfips, state_to_state_abbr, stfips_to_state_abbr, stfips_to_state = proc_state_lookup(st_lookup_csv)

    state_preds = []
    dates = []
    stackplot_str = "stackplot" if stackplot else "lines"


    ###  Plotting Loop
    for us_state in us_states:
        if us_state == 'US_GRID':

            ###  Plot US grid

            us_df = get_us_grid(us_subplot_grid_csv)
            fig = plt.figure(figsize=(54,36))
            gs = fig.add_gridspec(8,12)

            us_ax = fig.add_subplot(gs[0:2, 7:9])
            h1, l1, _, _, _ = plot_variant_predictions("US", us_ax, data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
            us_ax.set_title("United States", fontsize=32)
            us_ax.set_ylabel("Prevalence", fontsize=24)
            us_ax.get_legend().remove()

            for r in range(8):
                for c in range(12):
                    mask = (us_df.Row==r)&(us_df.Column==c)

                    if len(us_df[mask])==0: # and not unseen_regions:
                        pass
                    else:
                        ax = fig.add_subplot(gs[r,c])
                        state = us_df[mask]['Name'].values[0]
                        fips = state_to_stfips[state]
                        try:
                            h1, l1, samples, above_5_date_6172, variants = plot_variant_predictions(fips, ax, data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
                            dates.append((fips, above_5_date_6172))
                            state_preds.append((state, variants))
                        except:
                            ax.set_visible(False)
                            continue
                        ax.set_title(f"{state}", fontsize=30)
                        ax.set_ylabel("Prevalence", fontsize=24)
                        ax.get_legend().remove()

                        out_file_path = plot_dir_path /  f"{state}_predicted_variants_{name}.csv"
                        variants.to_csv(str(out_file_path))


            fig.autofmt_xdate()
            fig.legend(h1[::-1], l1[::-1], bbox_to_anchor=(0.45, 1), fontsize=32)
            plt.tight_layout()
            plot_file1_path = plot_dir_path / f"{us_state}_voc_prevalence_proportions_predictions_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file1_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()


        ## HHS grid
        elif us_state == 'HHS_GRID':

            ### Load the hhs grid and lookups for getting FIPS by HHS region
            hhs_grid = pd.read_csv(hhs_supplot_grid_csv)
            st_lookup = pd.read_csv(st_lookup_csv,names=['Name','ST','fips'])
            us_subplot = pd.read_csv(us_subplot_grid_csv)
            lookups = us_subplot.merge(st_lookup)

            fig, axes = plt.subplots(3, 4, figsize=(32,24))
            h, l = [], []

            for r in range(3):
                for c in range(4):
                    mask = (hhs_grid.Row==r)&(hhs_grid.Column==c)
                    ax = axes[r,c]
                    try:
                        ## set up mask for region to list of fips
                        hhs_region = hhs_grid[mask]['Name'].values[0]
                        hhs_id = hhs_grid[mask]['HHS'].values[0]
                        hhs_fips = list(set(lookups[lookups.HHS == hhs_id]['fips'].astype(str).str.zfill(2).values))

                        ## aggregate and name data for the region currently being plotted
                        hhs_data = data.reset_index()
                        hhs_data = hhs_data[hhs_data.fips.isin(hhs_fips)].groupby('date').sum(numeric_only=True)
                        hhs_data.loc[:,'fips'] = hhs_region
                        hhs_data.reset_index(inplace=True)
                        hhs_data.set_index(['fips','date'],inplace=True)
                        #print(hhs_region,hhs_fips,r,c)

                        # plot_state_variants(hhs_region, ax, hhs_data, stackplot=stackplot, rolling=rolling, start_at=start_at)
                        h, l, samples, above_5_date_6172, variants = plot_variant_predictions(hhs_region, ax, hhs_data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
                        dates.append((hhs_region, above_5_date_6172))
                        state_preds.append((hhs_region, variants))

                        #h, l = ax.get_legend_handles_labels()
                        ax.get_legend().remove()
                        ax.set_title(f"{hhs_region}", fontsize=30)
                        ax.set_ylabel("Prevalence", fontsize=24)
                        out_file_path = plot_dir_path /  f"{hhs_region}_predicted_variants_{name}.csv"
                        variants.to_csv(str(out_file_path))


                    except:
                        #print("skipping",r,c)
                        ax.set_visible(False)
                        # continue


            fig.autofmt_xdate()
            fig.legend(h[::-1], l[::-1], bbox_to_anchor=(0.05,.33 ), fontsize=32)
            #fig.legend(loc='lower left', fontsize=32)

            plt.tight_layout()
            plot_file1_path = plot_dir_path / f"{us_state}_voc_prevalence_proportions_predictions_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file1_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()



        ###  Plot US alone
        elif us_state == 'US':
            fig, ax = plt.subplots(figsize=(10,8))
            h1, l1, _, _, variants = plot_variant_predictions("US", ax, data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
            ax.set_title(f"United States", fontsize=30)
            ax.set_ylabel("Prevalence", fontsize=24)
            ax.legend(h1, l1, loc="upper left")
            fig.autofmt_xdate()
            plt.tight_layout()
            plot_file3_path = plot_dir_path / f"{us_state}_only_voc_prevalence_proportions_predictions_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file3_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()

            out_file_path = plot_dir_path /  f"{us_state}_predicted_variants_{name}.csv"
            variants.to_csv(str(out_file_path))

        ###  Plot individual states
        else:
            st_name = state_labels('abbr', us_state, 'name', st_lookup_csv)
            st_fips = state_labels('abbr', us_state, 'fips', st_lookup_csv)

            fig, ax = plt.subplots(figsize=(10,8))
            h1, l1, _, above_5_date_6172, variants = plot_variant_predictions(st_fips, ax, data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
            ax.set_title(st_name, fontsize=30)
            ax.set_ylabel("Prevalence", fontsize=24)
            ax.legend(h1, l1, loc="upper left")
            fig.autofmt_xdate()
            plt.tight_layout()
            plot_file2_path = plot_dir_path / f"{us_state}_only_voc_prevalence_proportions_predictions_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file2_path), dpi=100, bbox_inches="tight", facecolor="white")

            out_file_path = plot_dir_path / f"{us_state}_predicted_variants_{name}.csv"
            variants.to_csv(str(out_file_path))

            plt.close()

    return state_preds


def apply_rules(name, rules):
    for orig, replacement in rules.items():
        name = re.sub(orig, replacement, name)

    return name

def aggregate_with_rules(rules, names, variants):
    data = variants.copy()
    data.columns = [apply_rules(c, rules) for c in data.columns]
    data = data.groupby(data.columns, axis=1).sum()
    data["other"] = data[[c for c in data.columns if c not in names or c == "other"]].sum(axis=1)
    data = data.drop(columns = [c for c in data.columns if c not in names and c != "other"])
    names_in_col = [c for c in names if c in data.columns]
    names_not_found = [c for c in names if c not in data.columns]
    if names_not_found:
        print(f"Did not find variants {','.join(names_not_found)} in the base data")
    data = data[names_in_col + ["other"]]

    return data

def apply_summary(target, aliases):
    for umbrella, alias_list in aliases.items():
        if target in alias_list:
            return umbrella
    return target

def aggregate_with_aliases(aliases, names, variants):
    data = variants.copy()
    mapped_cols = [apply_summary(c, aliases) for c in data.columns]
    data.columns = mapped_cols
    data = data.T.groupby(level=0).sum().T
    names_list = list(names)
    other_cols = [c for c in data.columns if c not in names_list or c == "other"]
    data["other"] = data[other_cols].sum(axis=1) if other_cols else 0.0
    names_in_col = [c for c in names_list if c in data.columns and c != "other"]
    names_not_found = [c for c in names_list if c not in data.columns]
    if names_not_found:
        print(f"Did not find variants {','.join(names_not_found)} in the base data")
    return data[names_in_col + ["other"]]


def aggregate_with_tree_nia(
    selected_names: list[str],
    variants: pd.DataFrame,
    aliasor: Aliasor,
    resolve_recombinants: bool = True,
) -> pd.DataFrame:
    """Fold every column in `variants` into its nearest selected ancestor in `selected_names` (or 'other')."""
    names_list = [n for n in selected_names if n and n != "other"]
    selected_set = set(names_list)

    def _map_col(col: str) -> str:
        if col == "other":
            return "other"
        if col in selected_set:
            return col
        visited: set[str] = {col}
        curr = col
        while curr != "":
            parent = _resolve_parent(aliasor, curr, resolve_recombinants)
            if parent in visited and parent != "":
                break
            if parent in selected_set:
                return parent
            visited.add(parent)
            curr = parent
        return "other"

    grouped_series: dict[str, pd.Series] = {
        name: pd.Series(0.0, index=variants.index) for name in names_list + ["other"]
    }
    for col in variants.columns:
        target = _map_col(str(col))
        grouped_series[target] = grouped_series[target] + variants[col]

    return pd.DataFrame(grouped_series, index=variants.index)[names_list + ["other"]]


def _is_auto_var_spec(spec) -> bool:
    """Return True when `user_var_list` requests automatic Contour VLOpt selection."""
    if spec is None:
        return True
    if isinstance(spec, str):
        cleaned = spec.strip().upper()
        return cleaned in ("", "AUTO")
    if isinstance(spec, (list, tuple)):
        tokens = [str(x).strip().upper() for x in spec if str(x).strip()]
        return len(tokens) == 0 or tokens == ["AUTO"]
    return False


def _is_legacy_var_spec(spec) -> bool:
    """Return True when `user_var_list` explicitly requests legacy hardcoded focus/combined lists."""
    if isinstance(spec, str):
        return spec.strip().upper() == "LEGACY"
    if isinstance(spec, (list, tuple)):
        tokens = [str(x).strip().upper() for x in spec if str(x).strip()]
        return tokens == ["LEGACY"]
    return False


def _resolve_target_fips(us_states_cfg: list[str], st_lookup_csv: str) -> str:
    """Map requested `us_states` list to target FIPS string for Variant List Optimizer."""
    national_tokens = {"US", "USA", "US_GRID", "HHS_GRID", "ALL"}
    if not us_states_cfg or any(s in national_tokens for s in us_states_cfg) or len(us_states_cfg) > 5:
        return "US"
    fips_codes: list[str] = []
    for st in us_states_cfg:
        fips = state_labels("abbr", st, "fips", st_lookup_csv)
        if fips:
            fips_codes.append(str(fips))
    return ",".join(fips_codes) if fips_codes else "US"


@cache
def proc_state_lookup(data_path=DEFAULT_ST_LOOKUP):
    """
    Create some useful lookup dictionaries from a data csv with . . .
    State,ST,fips
    """
    state_to_stfips_df = pd.read_csv(data_path, header=None, dtype={"2":str})
    state_to_stfips_df[2] = state_to_stfips_df[2].astype(str).str.zfill(2)
    state_to_stfips = state_to_stfips_df.set_index(0)[2].to_dict()
    state_to_state_abbr = state_to_stfips_df.set_index(0)[1].to_dict()
    stfips_to_state = state_to_stfips_df.set_index(2)[0].to_dict()
    stfips_to_state_abbr = state_to_stfips_df.set_index(2)[1].to_dict()


    return state_to_stfips, state_to_state_abbr, stfips_to_state_abbr, stfips_to_state

def state_labels(label_in,label,label_out,data_path=DEFAULT_ST_LOOKUP):

    mapping = pd.read_csv(data_path, header=None, dtype={"2":str})
    mapping[2] = mapping[2].astype(str).str.zfill(2)
    cols= ['name','abbr','fips']
    mapping.columns = cols

    if (label_in in cols) & (label_out in cols):
        matches = mapping[mapping[label_in] == label][label_out].values
        output = matches[0] if len(matches) > 0 else ''
    else:
        output = ''

    return output




@app.command()
def main(
    us_states: Annotated[str, typer.Option("--us-states", "--us_states", help="(comma-separated list of state abbreviation(s))")] = None,
    plot_grid: Annotated[str, typer.Option("--plot-grid", "--plot_grid", help="(plot the US grid of all states)")] = None,
    user_var_list: Annotated[str, typer.Option("--user-var-list", "--user_var_list", help="('Auto' [default] for Contour VLOpt, or comma-separated list of variants to plot)")] = None,
    num_opt_variants: Annotated[int, typer.Option("--num-opt-variants", "--num_opt_variants", help="(Max number of variants to select in 'Auto' mode, default 12)")] = None,
    vlopt_slot_cost: Annotated[float, typer.Option("--vlopt-slot-cost", "--vlopt_slot_cost", help="(Dynamic Behavior x Support slot-cost threshold for 'Auto' mode; set 0 for fixed size)")] = None,
    vlopt_window_weeks: Annotated[int, typer.Option("--vlopt-window-weeks", "--vlopt_window_weeks", help="(Trailing lookback weeks used by Contour VLOpt in 'Auto' mode)")] = None,
    num_weeks_to_plot: Annotated[str, typer.Option("--num-weeks-to-plot", "--num_weeks_to_plot", help="(number of weeks to plot)")] = None,
    last_date: Annotated[str, typer.Option("--last-date", "--last_date", help="(Last date of data to consider, default to today if None given)")] = None,
    st_lookup_csv: Annotated[str, typer.Option("--st-lookup-csv", "--st_lookup_csv", help="State, ST, fips csv path")] = None,
    us_subplot_grid_csv: Annotated[str, typer.Option("--us-subplot-grid-csv", "--us_subplot_grid_csv", help="US subplot grid csv path")] = None,
    hhs_subplot_grid_csv: Annotated[str, typer.Option("--hhs-subplot-grid-csv", "--hhs_subplot_grid_csv", help="HHS subplot grid csv path")] = None,
    indir: Annotated[str, typer.Option(help="input directory")] = None,
    outdir: Annotated[str, typer.Option(help="output directory")] = None,
    config: Annotated[str, typer.Option(help="json config file path")] = None,
    ):

    config_path = Path(config) if config is not None else None

    config_default = {
        "us_states": ["HHS_GRID", "VA", "US_GRID"],
        "plot_grid": "True",
        "user_var_list": "Auto",
        "num_opt_variants": 12,
        "vlopt_slot_cost": 0.004,
        "vlopt_window_weeks": 12,
        "num_weeks_to_plot": "26",
        "last_date": date.today().isoformat(),
        "st_lookup_csv": DEFAULT_ST_LOOKUP,
        "us_subplot_grid_csv": DEFAULT_US_GRID,
        "hhs_subplot_grid_csv": DEFAULT_HHS_GRID,
        "indir": DEFAULT_INDIR,
        "outdir": DEFAULT_OUTDIR,
    }

    print(f"{Path.cwd()=}    {config_path=}")
    config = config_default.copy()
    if config_path is not None and config_path.exists():
        print(f"Reading config: {str(config_path)}")
        with config_path.open() as fh:
            loaded_cfg = {k: v for k, v in json.load(fh).items() if v is not None and v != ""}
            config.update(loaded_cfg)

    ### Regularize inputs from config file
    if config["us_states"]:
        if isinstance(config["us_states"], str):
            config["us_states"] = [x.strip().upper() for x in config["us_states"].split(",") if x.strip()]
        else:
            config["us_states"] = [s.upper() for s in config["us_states"]]
    if isinstance(config["user_var_list"], str):
        config["user_var_list"] = [x.strip() for x in config["user_var_list"].split(",") if x.strip()]


    # Process CLI args and override the file and defaults . . .
    if us_states:
        config["us_states"] = [x.strip().upper() for x in us_states.split(",") if x.strip()]
    if plot_grid:
        config["plot_grid"] = plot_grid
    if user_var_list is not None:
        config["user_var_list"] = [x.strip() for x in user_var_list.split(",") if x.strip()]
    if num_opt_variants is not None:
        config["num_opt_variants"] = int(num_opt_variants)
    if vlopt_slot_cost is not None:
        config["vlopt_slot_cost"] = float(vlopt_slot_cost)
    if vlopt_window_weeks is not None:
        config["vlopt_window_weeks"] = int(vlopt_window_weeks)
    if num_weeks_to_plot:
        config["num_weeks_to_plot"] = num_weeks_to_plot
    if last_date:
        config["last_date"] = last_date
    last_date = config["last_date"]
    if st_lookup_csv:
        config["st_lookup_csv"] = st_lookup_csv
    if us_subplot_grid_csv:
        config["us_subplot_grid_csv"] = us_subplot_grid_csv
    if hhs_subplot_grid_csv:
        config["hhs_subplot_grid_csv"] = hhs_subplot_grid_csv
    if indir:
        config["indir"] = indir
    if outdir:
        config["outdir"] = outdir

    ## Calculate other parameters from the provided inputs and echo before running anything
    ### paths
    indir_path = Path(config["indir"])
    in_data_path = indir_path / "outbreak_info_variants_states_long.csv"
    if not in_data_path.exists() and (indir_path / "outbreak_info_variants_states_long.csv.gz").exists():
        in_data_path = indir_path / "outbreak_info_variants_states_long.csv.gz"
    outdir_path = Path(config["outdir"])

    valid_last_date = False
    try:
        valid_last_date = bool(parser.parse(str(last_date)))
    except ValueError:
        valid_last_date = False
        print(f"{last_date} is an invalid date, no truncation performed")

    ## Dates for plotting
    if config["num_weeks_to_plot"]:
        num_weeks = int(config["num_weeks_to_plot"])
        if valid_last_date:
            start_date = pd.to_datetime(last_date, utc=False) - np.timedelta64(num_weeks, "W")
        else:
            start_date = pd.to_datetime("now", utc=False) - np.timedelta64(num_weeks, "W")
    else:
        start_date = None

    ### Report parameters of this run to STDOUT
    print(f"{config['indir'] = }")
    print(f"{config['outdir'] = }",f"{outdir_path}")
    print(f"{config['us_states'] = }")
    print(f"{config['user_var_list'] = }")
    print(f"{config['num_opt_variants'] = }")
    print(f"{config['vlopt_slot_cost'] = }")
    print(f"{config['vlopt_window_weeks'] = }")
    print(f"{config['num_weeks_to_plot'] = }",f"{start_date =}")
    print(f"{config['last_date'] = }",f"{last_date =}")
    print(f"{config['us_subplot_grid_csv'] = }")
    print(f"{config['hhs_subplot_grid_csv'] = }")
    print(f"{config['plot_grid'] = }")

    ### Read input files and arrange for processing
    raw_variants_df = pd.read_csv(str(in_data_path), dtype={"fips":str}, parse_dates=["date"], low_memory=False)
    raw_variants_df["fips"] = raw_variants_df["fips"].astype(str).apply(
        lambda s: s.zfill(2) if s.isdigit() else s
    )
    if valid_last_date:
        print(f"Last date is {last_date}")
        raw_variants_df = raw_variants_df[raw_variants_df["date"] <= pd.to_datetime(last_date)].copy()

    # Synthesize national "US" rows if absent (e.g. when running on state-only archive)
    if "US" not in set(raw_variants_df["fips"].unique()):
        us_agg = (
            raw_variants_df.groupby(["date", "lineage"], as_index=False)["lineage_count"]
            .sum()
            .assign(fips="US")
        )
        raw_variants_df = pd.concat([raw_variants_df, us_agg], ignore_index=True)

    has_total_count = (
        "total_count" in raw_variants_df.columns and raw_variants_df["total_count"].notna().any()
    )
    total_by_fips_date = (
        raw_variants_df.groupby(["fips", "date"])["total_count"].max()
        if has_total_count
        else None
    )
    dedup_long_df = raw_variants_df.groupby(
        ["fips", "date", "lineage"], as_index=False
    )["lineage_count"].mean()
    unique_lineages = dedup_long_df["lineage"].unique().tolist()

    def _fold_long_to_wide(selected_names: list[str], aliasor_obj: Aliasor) -> pd.DataFrame:
        names_list = [n for n in selected_names if n and n != "other"]
        selected_set = set(names_list)
        col_map: dict[str, str] = {}
        for lin in unique_lineages:
            s_lin = str(lin)
            if s_lin in ("other", "Other"):
                col_map[lin] = "other"
            elif s_lin in selected_set:
                col_map[lin] = s_lin
            else:
                visited: set[str] = {s_lin}
                curr = s_lin
                mapped = "other"
                while curr != "":
                    parent = _resolve_parent(aliasor_obj, curr, True)
                    if parent in visited and parent != "":
                        break
                    if parent in selected_set:
                        mapped = parent
                        break
                    visited.add(parent)
                    curr = parent
                col_map[lin] = mapped

        folded_long = dedup_long_df.assign(
            mapped_lineage=dedup_long_df["lineage"].map(col_map)
        )
        wide = (
            folded_long.pivot_table(
                index=["fips", "date"],
                columns="mapped_lineage",
                values="lineage_count",
                aggfunc="sum",
            )
            .fillna(0.0)
            .sort_index()
        )
        for col in names_list + ["other"]:
            if col not in wide.columns:
                wide[col] = 0.0
        if total_by_fips_date is not None:
            unaccounted = (
                total_by_fips_date.reindex(wide.index) - wide[names_list + ["other"]].sum(axis=1)
            ).clip(lower=0.0).fillna(0.0)
            wide["other"] = wide["other"] + unaccounted
        out_wide = wide[names_list + ["other"]]
        out_wide.columns.name = None
        return out_wide

    outdir_path.mkdir(exist_ok=True, parents=True)
    run_namer = load_aliasor(indir_path / "alias_key.json")

    ### Select and fold variants according to mode: Auto (default), manual list, or Legacy
    if _is_auto_var_spec(config["user_var_list"]):
        max_k = int(config["num_opt_variants"])
        slot_cost_val = float(config["vlopt_slot_cost"])
        win_weeks = int(config["vlopt_window_weeks"])
        target_fips = _resolve_target_fips(config["us_states"], config["st_lookup_csv"])
        eff_end_date = last_date if valid_last_date else None

        print(
            f"Running Contour-Regularized VLOpt (Auto mode): max_variants={max_k}, "
            f"slot_cost={slot_cost_val}, window_weeks={win_weeks}, target_fips={target_fips}"
        )
        sel_result = select_variant_list(
            dedup_long_df,
            end_date=eff_end_date,
            window_weeks=win_weeks,
            fips_list=target_fips,
            fallback_fips="US",
            max_variants=max_k,
            dynamic_sizing=(slot_cost_val > 0.0),
            slot_cost=slot_cost_val,
            weighting_mode="contour",
            resolve_recombinants=True,
            aliasor=run_namer,
        )
        selected_list = sel_result.variants
        print(f"Auto-selected {len(selected_list)} variants: {selected_list}")

        auto_variants = _fold_long_to_wide(selected_list, run_namer)
        auto_variants.reset_index().to_csv(str(outdir_path / "auto_variants.csv"), index=False)
        (outdir_path / "auto_selected_variants.json").write_text(
            json.dumps(sel_result.to_dict(), indent=2)
        )
        shares_map = sel_result.metadata.get("folded_recent_4w_shares", {})
        pd.DataFrame(
            [
                {
                    "rank": idx + 1,
                    "variant": v,
                    "recent_4w_folded_share": shares_map.get(v, 0.0),
                    "effective_fips": sel_result.metadata.get("effective_fips", target_fips),
                    "end_date": sel_result.metadata.get("end_date", ""),
                }
                for idx, v in enumerate(selected_list)
            ]
        ).to_csv(str(outdir_path / "auto_selected_variants_summary.csv"), index=False)

        named_data = {"Auto": auto_variants}

    elif _is_legacy_var_spec(config["user_var_list"]):
        focused_variants = _fold_long_to_wide(focus_names, run_namer)
        combined_variants = _fold_long_to_wide(list(combined_names), run_namer)
        focused_variants.reset_index().to_csv(str(outdir_path / "focused_variants.csv"), index=False)
        combined_variants.reset_index().to_csv(str(outdir_path / "combined_variants.csv"), index=False)
        named_data = {focus_name: focused_variants, "Combined": combined_variants}

    else:
        manual_list = [s.upper() for s in config["user_var_list"] if s]
        user_variants = _fold_long_to_wide(manual_list, run_namer)
        user_variants.reset_index().to_csv(str(outdir_path / "user_provided_variants.csv"), index=False)
        named_data = {"User_Provided": user_variants}


    # MAIN EXECUTION LOOP
    ### loops over variant list sets, type of plots, and levels of smoothing

    for name, data in named_data.items():
        print("On", name)
        for stack in range(2):
            for roll in range(2):
                plot_gt(stack, roll, data, name, config['us_states'], start_date,
                        config["st_lookup_csv"], config["us_subplot_grid_csv"], config['hhs_subplot_grid_csv'], outdir_path)

            plot_predictions(stack, data, name, config['us_states'],
                             config["st_lookup_csv"], config["us_subplot_grid_csv"], config['hhs_subplot_grid_csv'], start_date, outdir_path)

if __name__ == "__main__":
    app()
