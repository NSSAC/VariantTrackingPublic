#!/usr/bin/env python3
# coding: utf-8

import pandas as pd
import numpy as np
from glob import glob
import seaborn as sns
from matplotlib import pyplot as plt
import matplotlib.dates as mdates 
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import datetime
import requests
import json
import time
from statsmodels.stats.proportion import proportion_confint
import sys
_pull_bin = Path(__file__).resolve().parents[2] / 'VTP_pull' / 'bin'
if _pull_bin.exists() and str(_pull_bin) not in sys.path:
    sys.path.insert(0, str(_pull_bin))
import pull_strain_data

from logging import getLogger, basicConfig

basicConfig()
logger = getLogger(__name__)

#logger.setLevel('DEBUG')

plot_dir = Path("/project/nssac_covid19/COVID-19_commons/data/plots/")
now = datetime.datetime.now().strftime("%Y-%m-%d")
plot_dir = plot_dir / now

"""To plot. Arguments in a list will be plotted together"""
#strains = ["B.1.1.529",\
#           "BA.2","BA.4","BA.4.6","BA.5","BA.2.75","BF.7", ["B.1.1.529", "BA.1", "BA.1.1", "BA.2","BA.2.12.1","BA.4","BA.5","BA.2.75","BF.7"], ["B.1.617.2", 'AY.1','AY.10','AY.11','AY.12','AY.2','AY.3',\
#'AY.3.1','AY.4','AY.5','AY.6','AY.7','AY.9']]
strains=[]
parent_strains = ["B.1.1.529","BA.2","BA.4","BA.4.6","BA.5","BA.2.75","B.1.617.2", "BQ.1","XBB","XBB.1.5","XBB.1.9","XBB.1.16", "XBB.2.3","EG.5","HK.1","BA.2.86","HV.1","FL.1"]
from pango_aliasor.aliasor import Aliasor
namer = Aliasor()
namer.enable_expansion()
for s in parent_strains:
    strains.append(list(namer.expand_compress(s)))


# strains = ["B.1.617.2", "B.1.617.1", "B.1.621","BA.2","BA.4","BA.5","BA.2.75", ["B.1.1.529", "BA.1", "BA.1.1", "BA.2","BA.2.12.1","BA.4","BA.5","BA.2.75"], ["B.1.617.2", 'AY.1','AY.10','AY.11','AY.12','AY.2','AY.3',\
# 'AY.3.1','AY.4','AY.5','AY.6','AY.7','AY.9']]
# strains = ["B.1.1.7", "B.1.1.529", "B.1.351", "B.1.429", "P.1", "B.1.617.2", "B.1.617.1", "AY.3", "AY.4","C.37", "B.1.621", ["B.1.1.529", "BA.1", "BA.1.1", "BA.2","BA.2.12.1","BA.4","BA.5"], ["B.1.617.2",\
#         'AY.1',\
#         'AY.10',\
#         'AY.11',\
#         'AY.12',\
#         'AY.2',\
#         'AY.3',\
#         'AY.3.1',\
#         'AY.4',\
#         'AY.5',\
#         'AY.6',\
#         'AY.7',\
#         'AY.9']]

data_save_strains = []
"""
data_save_strains = ['B.1.1.7',
                     'B.1.1.529',
                     'BA.1',
                     'BA.1.1',
                     'BA.2',
                     'BA.2.12.1',                     
                     'BA.4',
                     'BA.5',
                     'BA.2.75',
                     'B.1.351',
                     'P.1',
                     'B.1.617.1',
                     'B.1.617.2',
#                      'AY.3',
#                      'AY.4',
#                      'B.1.427',
#                      'B.1.429',
#                      'B.1.526',
#                      'B.1.526.1',
#                      'B.1.526.2',
#                      'C.37',
                     'B.1.621']
"""

import pandas as pd
pd.options.mode.chained_assignment = None 

def number_formatter(number, pos=None):
    """Convert a number into a human readable format."""
    percent = int(number*100)
    return f"{percent}%"

state_to_state_abbr = dict()
state_abbr_to_stfips = dict()
state_to_stfips = dict()
state_to_stfips_path ="/project/nssac_covid19/COVID-19_commons/2019-nCoV_stat-analyses/misc_data/stfips_to_state.csv"

with open(state_to_stfips_path) as src:
    for line in src.readlines():
        state, state_abbr, stfips = line.strip().split(",")
        state_to_state_abbr.update({state:state_abbr})
        state_abbr_to_stfips.update({state_abbr:stfips})
        state_to_stfips.update({state:stfips})


# def gen_logistic(x0):
#     return lambda x: 1 / (1 + np.exp(-0.07*(x-x0)))

# adaptive_variants = pd.read_csv("/project/biocomplexity/pjp2b/devel/adaptive_SEIR/notebooks/variant_prevalance.csv", parse_dates=["date"]).set_index("date")
# adaptive_variants.columns=["Adaptive Prevalence"]
# helix_total = pd.read_csv("/project/nssac_covid19/COVID-19_commons/data/helix-covid19db/counts_by_state.csv")

# with open("/project/nssac_covid19/COVID-19_commons/2019-nCoV_stat-analyses/notebooks/midpoints_2021-03-20.json") as src:
#     midpoints = json.load(src)

# state_variant_prevalence = adaptive_variants.reset_index()

# for state in state_to_stfips.values():
    
#     state_variant_prevalence[state] = range(state_variant_prevalence.shape[0])

#     try:
#         midpoint = pd.to_datetime(midpoints[state])
#     except:
#         midpoint = pd.to_datetime(max(midpoints.values()))

#     x0 = (midpoint - state_variant_prevalence.date.min()).days
#     logistic_func = gen_logistic(x0)
#     state_variant_prevalence[state] = state_variant_prevalence[state].apply(logistic_func)

# state_variant_prevalence = state_variant_prevalence.drop(columns=["Adaptive Prevalence"]).set_index("date")
path = "/project/nssac_covid19/COVID-19_commons/data/variants/outbreak_info_variants_states_long.csv"
logger.debug(f"{path} exists: {Path(path).exists()}")
variant_state_data = pd.read_csv(path, dtype={"fips":str})

def get_state_time_series(state, strain="B.1.617.2"):
    if state in ["United States", "US", "USA", "ALL"]:
        state = "US"
    if len(state) > 2:
        state = state_to_stfips[state]
    data = variant_state_data[variant_state_data.fips==state].copy()
    primary_strain=strain
    if type(strain) == list:
        #strain = [i for i in strain if i in data.lineage.unique()]
        #data = data[(data.lineage.isin(strain)) & (data.fips == state)] #.drop(columns=["fips", "lineage"]).reset_index(drop=True)
        #summed = data.groupby("date")[["lineage_count", "lineage_count_rolling", "proportion"]].sum() #[data.lineage == "AY.7"].shape
        #data = data.groupby("date")[["total_count", "total_count_rolling"]].mean()
        #data = pd.concat([data, summed], axis=1).reset_index()
        primary_strain=strain[0]
        data=pull_strain_data.alias_namespace(data, {primary_strain:strain[1:]})
    data = pull_strain_data.decorate_prevalence(data)
    data = data[(data.lineage == primary_strain)]
    #data = data[(data.lineage == strain) & (data.fips == state)].drop(columns=["fips", "lineage"]).reset_index(drop=True)
        
    return data

def get_state_time_series_helix(state):
    helix = helix_total[helix_total.state == state]
    try:
        cis = helix.apply(lambda row: proportion_confint(row.all_SGTF, row.positive, method="jeffreys"), axis=1)
        lower, upper = zip(*cis.to_numpy())
    except:
        upper = helix.all_SGTF / helix.positive
        
    helix["proportion_ci_lower"] = lower
    helix["proportion_ci_upper"] = upper
    helix["proportion"] = helix.all_SGTF / helix.positive
    helix = helix.rename(columns={"collection_date":"date", "positive":"total_count", "all_SGTF":"lineage_count"})
    helix.date = pd.to_datetime(helix.date)
    helix.date = helix.date.apply(lambda row: pd.to_datetime(row, format="%Y-%dm-%d").date())
    return helix

def number_formatter(number, pos=None):
    """Convert a number into a human readable format."""
    if number*100 < 10.0:
        percent = round(number*100,1)
    else:
        percent = int(number*100)
    return f"{percent}%"

# def number_formatter(number, pos=None):
#     """Convert a number into a human readable format."""
#     percent = int(number*100)
#     return f"{percent}%"

def plot_state_strain(state, strain, ax, extra_title=""):

    strain_str = strain if type(strain) == str else f"{strain[0]}_and_sublineages"

    ax.xaxis_date()
    if state != "United States":
        state_abbr = state_to_state_abbr[state]
    else:
        state_abbr = "US"
#     if strain == "B.1.1.7" and state_abbr in ["CA", "AZ", "TX", "IL", "IN", "LA", "FL", "GA", "PA", "NC", "MI", "MA", "MN"]:
#         x = get_state_time_series_helix(state_abbr)
#         source = "Helix"
#     else:
    x = get_state_time_series(state, strain)
    source = "cov-spectrum"
#         x = get_state_time_series_helix(state_abbr)
#         source = "Helix\n(Andersen Lab Method)"
    
    x.date = pd.to_datetime(x.date)
    last_sample = str(x.date.max()).split()[0]
    if x.shape[0] != 0:
        x.plot(x="date", y="proportion", linewidth=2.5, ax=ax, label=f"% {strain_str}")
        primary_strain=strain
        ax.fill_between(x.date.values, x.proportion_ci_lower.values, x.proportion_ci_upper.values, color="pink", alpha=0.4)
#         if state == "Virginia":
#             adaptive_variants = pd.read_csv("/project/biocomplexity/pjp2b/devel/adaptive_SEIR/notebooks/variant_prevalance.csv", parse_dates=["date"]).set_index("date")
#             adaptive_variants.columns=["Adaptive Prevalence"]
#         if strain == "B.1.1.7":
#             if state_abbr != "US":
#                 state_variant_prevalence.loc[x.date.min():now][state_abbr_to_stfips[state_abbr]].plot(ax=ax, linestyle="--", linewidth=1, color="green", label="Adaptive Prevalence")
        twinx = ax.twinx()
        twinx.bar(x.date, x.total_count, alpha=0.2)
        # ax.autofmt_xdate()
        ax.yaxis.set_major_formatter(FuncFormatter(number_formatter))
        ax.tick_params(axis="y", labelsize=16)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
        ax.tick_params(axis="y", labelsize=16)
        twinx.tick_params(axis="y", labelsize=16)
        ax.legend(loc="upper left")
        twinx.set_ylabel("All Lineage Total Sequences", fontsize=10)
#         latest_percent = round(100*x.lineage_count.rolling(7).sum().iloc[-1] / x.total_count.rolling(7).sum().iloc[-1], 1)
        latest_percent = round(100*x.proportion.iloc[-1], 1)
#         upper_percent = round(100*x.proportion_ci_upper.rolling(7).mean().iloc[-1], 1)
#         lower_percent = round(100*x.proportion_ci_lower.rolling(7).mean().iloc[-1], 1)
        if not np.isnan(latest_percent):
#             latest_percent = f" - {latest_percent}%\nCI: {lower_percent}% - {upper_percent}%"
            latest_percent = f" - {latest_percent}%"
        else:
            latest_percent = ""
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.text(0.5, 0.5, "No Data", fontsize=24, horizontalalignment='center', 
                verticalalignment='center', transform=ax.transAxes)
        latest_percent = ""
    ax.set_title(state + latest_percent + extra_title+f"\nLast Sample: {last_sample}", fontsize=24)

def get_us_grid():
    stat_notes = "/project/nssac_covid19/COVID-19_commons/2019-nCoV_stat-analyses/notebooks/"
    state_hhs = pd.read_csv(stat_notes+'../misc_data/state_hhs_map.csv',usecols=[0,1,2,3],names=['sFIPS','HHS','state','StateName'],dtype=str)
    state_hhs['HHS'] = state_hhs.HHS.apply(lambda x: 'HHS Region {}'.format(x))
    us_df = pd.read_csv(stat_notes+'../misc_data/us_subplot_grid.csv')
    
    return us_df

for strain in strains:
    
    print(strain)
    
    strain_str = strain if type(strain) == str else f"{strain[0]} and sublineages"

    us_df = get_us_grid()
    fig = plt.figure(figsize=(54,36)) 
    gs = fig.add_gridspec(8,12)

    us_ax = fig.add_subplot(gs[0:2, 7:9])

    plot_state_strain("United States", strain, us_ax)

    for r in range(8):
        for c in range(12):
            mask = (us_df.Row==r)&(us_df.Column==c)

            if len(us_df[mask])==0: # and not unseen_regions:
                pass
    #                 ax.set_visible(False)
            else:
                ax = fig.add_subplot(gs[r,c])
                state = us_df[mask]['Name'].values[0]
                plot_state_strain(state, strain, ax)

    plt.tight_layout()
    plt.suptitle(f"Estimated Variant Prevalence: {strain_str}\n(Data as of {now})", x=0.5, y=1.03, fontsize=40)
    plt.savefig(plot_dir / f"strain_{strain_str}_state_grid.png", dpi=100, bbox_inches="tight")
    plt.close()
    
    fig, ax = plt.subplots(figsize=(10,8))
    plot_state_strain("Virginia", strain, ax, extra_title = f" ({strain_str})")
    plt.savefig(plot_dir / f"strain_{strain_str}_virginia.png", dpi=100, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(10,8))
    plot_state_strain("United States", strain, ax, extra_title = f" ({strain_str})")
    plt.savefig(plot_dir / f"strain_{strain_str}_USA.png", dpi=100, bbox_inches="tight")
    plt.close()

us_df = get_us_grid()
states = list(us_df.Name.to_numpy()) + ["United States"]
state_dfs = dict()
# strains = ["B.1.1.7", "B.1.351", "B.1.429", "P.1", "B.1.617.2", "B.1.617.1", "AY.3", "AY.4", "B.1.526", "B.1.526.1", "B.1.526.2", "C.37"]

# for state in states:
#     state_df = []
#     for strain in strains:
#         state_abbr = state_to_state_abbr[state] if state in state_to_state_abbr else "US"
#         if strain == "B.1.1.7" and state_abbr in ["CA", "AZ", "TX", "IL", "IN", "LA", "FL", "GA", "PA", "NC", "MI", "MA", "MN"]:
#             x = get_state_time_series_helix(state_abbr)
#             source = "Helix"
#         else:
#             x = get_state_time_series(state, strain)
#             source = "outbreak.info"
#         x.date = pd.to_datetime(x.date)
#         x = x.set_index("date")[["proportion"]].rolling(7).mean()
#         x.columns = [strain]
#         state_df.append(x)
# #         break
#     x = pd.concat(state_df, axis=1)
#     state_dfs[state_abbr] = x
# #     break

# now = state_dfs["US"].dropna().index.max() #datetime.datetime.now().strftime("%Y-%m-%d")

# fig = plt.figure(figsize=(54,36)) 
# gs = fig.add_gridspec(8,12)

# us_ax = fig.add_subplot(gs[0:2, 7:9])
# state_dfs["US"].plot(ax=us_ax, legend=False)
# state_variant_prevalence.mean(axis=1).loc["2021-01-01":now].plot(ax=us_ax, color="k", linestyle="--", alpha=0.6)    
# us_ax.set_title("United States", fontsize=24)
# us_ax.set_ylabel("Prevalence", fontsize=24)
# us_ax.set_ylim(0,1.05)

# for r in range(8):
#     for c in range(12):
#         mask = (us_df.Row==r)&(us_df.Column==c)

#         if len(us_df[mask])==0: # and not unseen_regions:
#             pass
#         else:
#             ax = fig.add_subplot(gs[r,c])
#             state = us_df[mask]['Name'].values[0]
#             state_variant_prevalence[state_to_stfips[state]].loc["2021-01-01":now].plot(ax=ax, color="k", linestyle="--", alpha=0.6, label="B117 Adaptive Prevalence")
#             abbr = state_to_state_abbr[state]
#             try:
#                 state_dfs[abbr].plot(ax=ax)
#             except:
#                 ax.set_visible(False)
#                 continue
#             ax.set_title(state, fontsize=24)
#             ax.set_ylabel("Prevalence", fontsize=20)
#             ax.set_ylim(0,1.05)
#             h1, l1 = ax.get_legend_handles_labels()
#             ax.get_legend().remove()
        
# fig.autofmt_xdate()
# fig.legend(h1, l1, bbox_to_anchor=(0.45, 0.98), fontsize=24)
# plt.tight_layout()
# plt.savefig(plot_dir / f"all_strains_summary_grid.png", dpi=100, bbox_inches="tight")
# plt.close()

#All strains, USA
# fig, ax = plt.subplots(figsize=(10,8))
# us_ax = ax
# now = state_dfs["US"].dropna().index.max()
# state_dfs["US"].loc["2020-12-01":].plot(ax=us_ax)
# us_variant = pd.DataFrame(state_variant_prevalence.mean(axis=1))
# us_variant.columns = ["Estimated B.1.1.7 Growth"]
# us_variant.loc["2021-01-01":now].plot(ax=us_ax, color="k", linestyle="--", alpha=0.6, legend=True)    
# us_ax.set_title("United States", fontsize=24)
# us_ax.set_ylabel("Prevalence", fontsize=24)
# us_ax.set_ylim(0,1.05)
# fig.autofmt_xdate()
# plt.tight_layout()
# plt.savefig(plot_dir / f"all_strains_summary_USA.png", dpi=100, bbox_inches="tight")
# plt.close()

#All strains, Virgina
# fig, ax = plt.subplots(figsize=(10,8))
# us_ax = ax
# now = state_dfs["VA"].dropna().index.max()
# state_dfs["VA"].loc[:now].plot(ax=us_ax)
# state_prevalence = state_variant_prevalence[["51"]]
# state_prevalence.columns = ["Estimated B.1.1.7 Growth"]
# state_prevalence.loc["2021-01-01":now].plot(ax=us_ax, color="k", linestyle="--", alpha=0.6, legend="Estimated B.1.1.7 Growth")    
# us_ax.set_title("Virginia", fontsize=24)
# us_ax.set_ylabel("Prevalence", fontsize=24)
# us_ax.set_ylim(0,1.05)
# us_ax.set_xlim(right=now)
# ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
# ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
# fig.autofmt_xdate()
# plt.tight_layout()
# plt.savefig(plot_dir / f"all_strains_summary_virginia.png", dpi=100, bbox_inches="tight")
# plt.close()

counts_dfs = []
prop_dfs = []
for state in list(state_to_state_abbr.keys()):
    for strain in data_save_strains:
        df = get_state_time_series(state, strain) #.set_index("date")
        df["state"] = state_to_stfips[state]
        try:
            props = df[["proportion", "date", "state"]].rename(columns={"proportion":strain})
            prop_dfs.append(props)
        except:
            print("No data for",state,strain)

if len(prop_dfs) == 0:
    print("length of prop_dfs = 0")
else:
    prop_df = pd.concat(prop_dfs, axis=0).groupby(["state", "date"]).sum().reset_index()
    prop_df.to_csv("/project/nssac_covid19/COVID-19_commons/data/variants/variant_proportions_by_state.csv", index=False)
