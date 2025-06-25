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
from typer_config import use_json_config
import json
from dateutil import parser

app = typer.Typer()
"""
CONFIG PARAMS
"""

namer=Aliasor()
namer.enable_expansion()

"""Variant Focus Params"""
focus_name = "Omicron"
focus_rules = dict() # Applied before filtering of names below
# focus_names = ("B.1.1.529", "BQ.1","XBB", "XBB.1.5", "CH.1", "XBB.1.9", "XBB.1.16", "XBB.2.3", "EG.5",
#                "BA.2.86","HK.1", "HV.1","JN.1", "JN.1.7", "JN.1.16", "JN.1.18", "LB.1", "KP.1",
#                "KP.2", "KP.3" )

focus_names = ["BA.2.86","JN.1","JN.1.13","JN.1.18","KP.2","KP.2.3","KP.3","KP.3.1","LB.1","LP.1","XEC"]

focus_rules=namer.partition_focus(focus_names)

"""Combined Lineages Params"""
combined_rules=dict()
combined_names = (
    'B.1.1.529',
    'B.1.1.7',
    'B.1.617',
    'B.1.621',
    'P.1',
    'XBB',
    )
combined_rules=namer.partition_focus(combined_names)

"""All Lineages Params"""
all_rules=dict()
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

all_rules=namer.partition_focus(all_names)
    
def get_state_variants(state, data_orig, rolling=False, normalize=True):
    
    data = data_orig.copy().loc[state]
    samples = data.sum(axis=1)
        
    if rolling:
        data = data.rolling(7).mean()
    else:  
        data = data.apply(lambda col: savgol_filter(col, 31, 1), axis=0)
        
    data = data.where(data > 0, other=0)
    data.other = data.other.replace(0, 0.001)
    if normalize:
        data = data.divide(data.sum(axis=1), axis=0)
    data["samples"] = samples
    data["days"] = data.index
    data.days = (data.days - data.index.min()).dt.days
    
    if state in ["US", "USA"]:
        data = data[data.samples > 200]
    
    return data

def train_state_prevalence_model(data):
    
    variants = len(data.columns) - 2
    long_data = data.melt(id_vars=["days", "samples"])
    long_data.samples = long_data.samples * 100 #So small numbers are still considered
    long_data.samples = long_data.samples * long_data.value
    long_data.samples = long_data.samples.apply(lambda row: floor(row)).replace(0, np.nan)
    long_data = long_data.dropna().sort_values("days").drop(columns=["value"]).rename(columns={"variable":"variant"})
    
    if variants > 1:
        model = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=5000, random_state=42)
    else:
        model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=42)
        
    model.fit(long_data.days.to_numpy().reshape(-1,1), long_data.variant, sample_weight=long_data.samples)
        
    return model

def predict_variants(state, data_orig, start_at, num_days_out=60, rolling=False, variants = [],):
    
    data = get_state_variants(state, data_orig, rolling=rolling)
    if variants:
        variants += ["samples", "days"]
        non_var_cols = [c for c in data.columns if c not in variants]
        data["other"] = data[non_var_cols].sum(axis=1)
        data = data[variants + ["other"]]
    data = data.loc[start_at:]
    data.days = data.apply(lambda row: (row.index - data.index.min()).days)["days"]

    variant_names = [c for c in data.columns if c not in ["samples", "days"]]
#     data = data[set(data.columns)]
    model = train_state_prevalence_model(data)
    num_days = (data.index.max() - data.index.min()).days + num_days_out
    
    x_pred = np.array(range(0, num_days)).reshape(-1,1)
    preds = model.predict_proba(x_pred)
    preds = pd.DataFrame(preds, columns=model.classes_)
    preds.index = pd.Series(preds.index).apply(lambda row: data.index.min() + np.timedelta64(row, "D"))
    for column in set(variant_names) - set(preds.columns):
        preds[column] = 0
    preds = preds[variant_names]
    
    return preds, data[["samples"]]

def plot_variant_predictions(state, ax, data_orig, num_days_out=60, stackplot=True, rolling=False, start_at = None, outdir="output"):
    
    if start_at is None:
        #start_at = pd.to_datetime("now", utc=True) - np.timedelta64(5, "M")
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
    ax.set_xlim(variants.index.min(), variants.index.max())
    above_5 = "" #str(above_5).split()[0]
    ##out_file_path = Path(outdir) / f"predicted_variants_{state}.csv"
    #variants.to_csv(str(out_file_path))
    
    return lines, past_variants.columns, samples, above_5, variants

def plot_state_variants(state, ax, data_orig, rolling=False, normalize=True, stackplot=True, start_at="2021-01-01", variant_names = None):
    
    if variant_names is not None:
        variant_names = list(variant_names)
        data = data[variant_names]
        
    else:
        data = data_orig.copy()
        variant_names = data.columns

    data = get_state_variants(state, data, rolling=rolling, normalize=normalize)
    data = data.loc[start_at:]
    data = data.drop(columns=["samples", "days"])
        
    if stackplot:
        ax.set_prop_cycle(color=get_color_map("tab20", data.shape[1]))
        ax.stackplot(data.index, data.T, labels=data.columns)
    else:
        ax.set_prop_cycle(color=get_color_map("tab20", data.shape[1]))
        data.plot(ax=ax, linewidth=4)
    
    ax.legend(loc="upper left")   
    
    ax.set_ylim(0,1)
    ax.set_xlim(data.index.min(), data.index.max())

def get_color_map(name, number):
    cm = plt.get_cmap(name)
    cNorm  = colors.Normalize(vmin=0, vmax=number)
    scalarMap = mplcm.ScalarMappable(norm=cNorm, cmap=cm)
    tab_variant_colors = [scalarMap.to_rgba(i) for i in range(number)]
    return tab_variant_colors

def get_us_grid(data_path="/scif/apps/us_subplot_grid.csv"):
    # state_hhs = pd.read_csv(data_path,usecols=[0,1,2,3],names=['sFIPS','HHS','state','StateName'],dtype=str)
    # state_hhs['HHS'] = state_hhs.HHS.apply(lambda x: 'HHS Region {}'.format(x))
    return pd.read_csv(str(data_path))

def plot_gt(stackplot, rolling, data, name, us_states = ['VA','US'], start_at = None,
            st_lookup_csv="/scif/apps/State_ST_fips.csv", 
            us_subplot_grid_csv="/scif/apps/us_subplot_grid.csv", 
            hhs_supplot_grid_csv="/scif/apps/hhs_subplot_grid.csv", plot_dir="output"):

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

            for r in range(3):
                for c in range(4):
                    mask = (hhs_grid.Row==r)&(hhs_grid.Column==c)
                    ax = axes[r,c]                    
                    try:
                        ## set up mask for region to list of fips
                        hhs_region = hhs_grid[mask]['Name'].values[0]
                        hhs_id = hhs_grid[mask]['HHS'].values[0]
                        hhs_fips = list(set(lookups[lookups.HHS == hhs_id]['fips'].astype(str).values))
                        # print(hhs_region,hhs_fips,r,c)
                        
                        ## aggregate and name data for the region currently being plotted
                        hhs_data = data.reset_index()
                        hhs_data = hhs_data[hhs_data.fips.isin(hhs_fips)].groupby('date').sum()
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
            st_name = state_labels('abbr',us_state,'name')
            st_fips = state_labels('abbr',us_state,'fips')
    
    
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
                     st_lookup_csv="/scif/apps/State_ST_fips.csv",
                     us_subplot_grid_csv="/scif/apps/us_subplot_grid.csv",
                     hhs_supplot_grid_csv="/scif/apps/hhs_subplot_grid.csv",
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
            plot_variant_predictions("US", us_ax, data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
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

            for r in range(3):
                for c in range(4):
                    mask = (hhs_grid.Row==r)&(hhs_grid.Column==c)
                    ax = axes[r,c]                    
                    try:
                        ## set up mask for region to list of fips
                        hhs_region = hhs_grid[mask]['Name'].values[0]
                        hhs_id = hhs_grid[mask]['HHS'].values[0]
                        hhs_fips = list(set(lookups[lookups.HHS == hhs_id]['fips'].astype(str).values))

                        ## aggregate and name data for the region currently being plotted
                        hhs_data = data.reset_index()
                        hhs_data = hhs_data[hhs_data.fips.isin(hhs_fips)].groupby('date').sum()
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
                        
                    except:
                        #print("skipping",r,c)
                        ax.set_visible(False)
                        # continue
                        

            fig.autofmt_xdate()
            fig.legend(h[::-1], l[::-1], bbox_to_anchor=(0.05,.33 ), fontsize=32)
            #fig.legend(loc='lower left', fontsize=32)

            plt.tight_layout()
            plot_file1_path = plot_dir_path / f"{us_state}_voc_prevalence_proportions_ground_truth_{stackplot_str}_{name}.png"
            plt.savefig(str(plot_file1_path), dpi=100, bbox_inches="tight", facecolor="white")
            plt.close()

    
    
        ###  Plot US alone
        elif us_state == 'US':
            fig, ax = plt.subplots(figsize=(10,8))
            h1, l1, _, _, _ = plot_variant_predictions("US", ax, data, stackplot=stackplot, start_at=prediction_start, outdir=plot_dir)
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
            st_name = state_labels('abbr',us_state,'name')
            st_fips = state_labels('abbr',us_state,'fips')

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
    data.columns = [apply_summary(c, aliases) for c in data.columns]
    data = data.groupby(data.columns, axis=1).sum()
    data["other"] = data[[c for c in data.columns if c not in names or c == "other"]].sum(axis=1)
    data = data.drop(columns = [c for c in data.columns if c not in names and c != "other"])
    names_in_col = [c for c in names if c in data.columns]
    names_not_found = [c for c in names if c not in data.columns]
    if names_not_found:
        print(f"Did not find variants {','.join(names_not_found)} in the base data")
    data = data[names_in_col + ["other"]]
    
    return data

@cache
def proc_state_lookup(data_path="/scif/apps/State_ST_fips.csv"):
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

def state_labels(label_in,label,label_out,data_path="/scif/apps/State_ST_fips.csv"):
    
    mapping = pd.read_csv(data_path, header=None, dtype={"2":str})
    mapping[2] = mapping[2].astype(str).str.zfill(2)
    cols= ['name','abbr','fips']
    mapping.columns = cols
    
    if (label_in in cols) & (label_out in cols):
        output = mapping[mapping[label_in] == label][label_out].values[0]
    else:
        output = ''
    
    return output
    
        


@app.command()
def main(
    us_states: Annotated[str, typer.Option(help="(comma-separated list of state abbreviation(s)")] = None,
    plot_grid: Annotated[str, typer.Option(help="(plot the US grid of all states)")] = None,
    user_var_list: Annotated[str, typer.Option(help="(comma-separated list of variants to plot")] = None,
    num_weeks_to_plot: Annotated[str, typer.Option(help="(number of weeks to plot)")] = None,
    last_date: Annotated[str, typer.Option(help="(Last date of data to consider, default to today if None given)")] = None,
    st_lookup_csv: Annotated[str, typer.Option(help="State, ST, fips csv path")] = None,
    us_subplot_grid_csv: Annotated[str, typer.Option(help="US subplot grid csv path")] = None,
    hhs_subplot_grid_csv:  Annotated[str, typer.Option(help="HHS subplot grid csv path")] = None,
    indir: Annotated[str, typer.Option(help="input directory")] = None,
    outdir: Annotated[str, typer.Option(help="output directory")] = None,
    config: Annotated[str, typer.Option(help="json config file path")] = "vtp_config.json",
    ):

    config_path = Path(config)

    config_default = {
        "us_states": ["HHS_GRID", "VA", "US_GRID"],
        "plot_grid": "True",
        "user_var_list": ["BA.2", "JN.1", "JN.1.13", "KP.2", "KP.2.3", "KP.3", "LB.1", "LP.1","XEC"],
        "num_weeks_to_plot": "26",
        "last_date": None,
        "st_lookup_csv": "/scif/apps/State_ST_fips.csv",
        "us_subplot_grid_csv": "/scif/apps/us_subplot_grid.csv",
        "hhs_subplot_grid_csv": "/scif/apps/hhs_subplot_grid.csv",
        "indir": "/scif/data/VTP_pull",
        "outdir": "/scif/data/VTP_plot_variant",
    }

    print(f"{Path.cwd()=}    {config_path=}")
    config = config_default
    if config_path.exists():
        print(f"Reading config: {str(config_path)}")
        with config_path.open() as fh:
            config.update(json.load(fh))
            
    ### Regularize inputs from config file
    if config["us_states"]:
        config["us_states"] = [s.upper() for s in config["us_states"]]
    if type(config["user_var_list"]) is str:
        config["user_var_list"] = [x.strip() for x in config["user_var_list"].split(",")]


    # Process CLI args and override the file and defaults . . .
    if us_states:
        config["us_states"] = [x.strip().upper() for x in us_states.split(",")]
    if plot_grid:
        config["plot_grid"] = plot_grid
    if user_var_list:
        config["user_var_list"] = [x.strip() for x in user_var_list.split(",")]
    if num_weeks_to_plot:
        config["num_weeks_to_plot"] = num_weeks_to_plot
    if last_date:
        config["last_date"] = last_date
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
    in_data_path = Path(config["indir"]) / "outbreak_info_variants_states_long.csv"
    outdir_path = Path(config["outdir"])
    ## Dates for plotting
    if config["num_weeks_to_plot"]:
        num_weeks = int(config["num_weeks_to_plot"])
        start_date = pd.to_datetime("now", utc=False) - np.timedelta64(num_weeks, "W")
        
        ## if last_date provided, calculate "start_date" based on it, rather than today
        if last_date:
            try:
                res = bool(parser.parse(last_date))
            except ValueError:
                res = False
        if res:    
            start_date = pd.to_datetime(last_date, utc=False) - np.timedelta64(num_weeks, "W")
    else:
        start_date = None
    
    
    
    ### Report parameters of this run to STDOUT
    print(f"{config['indir'] = }")
    print(f"{config['outdir'] = }",f"{outdir_path}")
    print(f"{config['us_states'] = }")
    print(f"{config['user_var_list'] = }")
    print(f"{config['num_weeks_to_plot'] = }",f"{start_date =}")
    print(f"{config['last_date'] = }",f"{last_date =}")
    print(f"{config['us_subplot_grid_csv'] = }")
    print(f"{config['hhs_subplot_grid_csv'] = }")
    print(f"{config['plot_grid'] = }")
    
    ### Read input files and arrange for processing
    # in_data_path = Path(config["indir"]) / "outbreak_info_variants_states_long.csv"
    variants = pd.read_csv(str(in_data_path), dtype={"fips":str}, parse_dates=["date"], low_memory=False)
    other_count = variants.pivot_table(index=["date","fips"], columns = "lineage", values="total_count", aggfunc = "mean")
    variants = variants.pivot_table(index=["fips","date"], columns = "lineage", values="lineage_count", aggfunc = "mean").fillna(0).sort_index()
    variants["other"] = other_count.max(axis=1) - variants.sum(axis=1)

    ###  Make the lists of variants to plot
    user_var_rules = dict()
    config["user_var_list"] = [s.upper() for s in config["user_var_list"]]
    user_var_rules = namer.partition_focus(config["user_var_list"])
    
    focused_variants = aggregate_with_aliases(focus_rules, focus_names, variants)
    user_variants = aggregate_with_aliases(user_var_rules, config["user_var_list"], variants)
    combined_variants = aggregate_with_aliases(combined_rules, combined_names, variants)
    #all_variants = aggregate_with_aliases(all_rules, all_names, variants)

    ## If last_date is provided truncate dataframes based on this last_date (for retrospective analysis of predictions)
    if last_date:
        try:
            res = bool(parser.parse(last_date))
        except ValueError:
            res = False
            print(f"{last_date} is an invalid date, no truncation performed")
        ### if the date is valid do the truncation
        if res:
            print(f"Last date is {last_date}")
            focused_variants = focused_variants[focused_variants.index.get_level_values('date') <= last_date]
            user_variants = user_variants[user_variants.index.get_level_values('date') <= last_date]
            combined_variants = combined_variants[combined_variants.index.get_level_values('date') <= last_date]
    
    ## Write the "clean variant count" data to file
    outdir_path = Path(config["outdir"])
    outdir_path.mkdir(exist_ok=True, parents=True)
    focused_variants.reset_index().to_csv(str(outdir_path / "focused_variants.csv"), index=False)
    user_variants.reset_index().to_csv(str(outdir_path / "user_provided_variants.csv"), index=False)
    combined_variants.reset_index().to_csv(str(outdir_path / "combined_variants.csv"), index=False)
    #all_variants.reset_index().to_csv(str(outdir_path / "all_variants.csv"), index=False)

    ## Setting up which variant lists to loop over and parse user list 
    ## Variant lists to include (add user provided and / or fixed based on lists at top) 
    if config["user_var_list"]:
        named_data = {"User_Provided":user_variants}
    else:
        named_data = {focus_name:focused_variants, "Combined":combined_variants}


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
