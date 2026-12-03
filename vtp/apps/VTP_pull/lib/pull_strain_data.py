#!/usr/bin/env python3
# coding: utf-8

import pandas as pd
import numpy as np
import requests
import json
import time

from sys import stderr
from datetime import datetime
from datetime import date
from statsmodels.stats.proportion import proportion_confint

from pango_aliasor.aliasor import Aliasor

from pathlib import Path
from functools import cache
import typer
typer.main.get_command_name = lambda name: name # override click changing underscores to dashes
from typing_extensions import Annotated

app = typer.Typer()

APPS_DIR = Path('/scif/apps') if Path('/scif/apps').exists() else Path(__file__).resolve().parents[2]
DEFAULT_ST_LOOKUP = str(APPS_DIR / 'State_ST_fips.csv')
DEFAULT_OUTDIR = '/scif/data/VTP_pull' if Path('/scif/data').exists() else './data'


vocs = (
    'B.1.1.7',
    'BA.1',
    'BA.1.1',
    'BA.2',
    'BA.2.12.1',
    'BA.4',
    'BA.4.1',
    'BA.4.6',
    'BA.5',
    'BA.5.1',
    'BA.5.2',
    'BA.5.2.1',
    'BA.2.75',
    'BA.2.75.1',
    'BA.2.75.2',
    'BF.7',
    'B.1.1.529',
    'B.1.351',
    'P.1',
    'B.1.617.1',
    'B.1.617.2',
    'B.1.617.3',
    'B.1.621',
    'CA.1',
    'BQ.1.1',
    'BN.1',
    'XBB',
    )

states = (
    'US', '01', '02', '04', '05', '06', '08', '09', '10', '11', '12', '13',
    '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26',
    '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38',
    '39', '40', '41', '42', '44', '45', '46', '47', '48', '49', '50', '51',
    '53', '54', '55', '56', '66', '69', '72', '78',
    )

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
    stfips_to_state_abbr = state_to_stfips_df.set_index(2)[1].to_dict()
    return state_to_stfips, state_to_state_abbr, stfips_to_state_abbr


def decorate_prevalence(df):
    """
    Assumes the df is one geographic surveillance bucket and all prevalences of variants will be calculated relative to that
    """
    #get the daily fraction just for fun / sanity check
    day_counts=df.pivot_table(index=["date"], columns = "lineage", values = "lineage_count", aggfunc=sum).fillna(0)
    day_prev = (day_counts.T / day_counts.sum(axis=1))
    df['daily_frac'] = [day_prev.loc[row,col] for row, col in tuple(zip(df["lineage"], df["date"]))]
    #"lineage_count_rolling", "7 day rolling average of samples assigned to the Pango lineage on that day",
    lcount_rolling = df.pivot(index="date", columns="lineage", values="lineage_count").fillna(0).rolling(7).mean().fillna(0).T
    df['lineage_count_rolling'] = [lcount_rolling.loc[row,col] for row, col in tuple(zip(df["lineage"], df["date"]))]
    #"total_count", "Total number of samples sequenced on a given day"
    total_samples=df.pivot(index="date", columns="lineage", values="lineage_count").sum(axis=1).fillna(0).T
    df["total_count"]=[total_samples.loc[row] for row in df["date"]]
    #"total_count_rolling", "7 day rolling average of total samples sequenced on that day"
    rolling_total=total_samples.rolling(7).mean().fillna(0)
    df['total_count_rolling'] = [rolling_total.loc[row] for row in df["date"]]
    #"proportion", "Estimated prevalence of a variant: lineage_count_rolling / total_count_rolling",
    df["proportion"]=(df["lineage_count_rolling"]/df["total_count_rolling"]).fillna(0)
    #"proportion_ci_lower", "95% confidence interval lower bound of estimated prevalence of a variant, calculated using Jeffrey's interval",
    #https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9258294/
    #https://outbreak.info/situation-reports/methods
    ci_list=[proportion_confint(lineage, total, method="jeffreys") if total > 0 else (0.0,1.0) for lineage, total in tuple(zip(df["lineage_count_rolling"],df["total_count_rolling"]))]
    df["proportion_ci_lower"], df["proportion_ci_upper"] = zip(*ci_list)
    return df

def get_state_time_series_spectrum(division):
    """
    Get aggregate variant information per state
    """
#     print(state, strain)
    ###  Andrew's approved URL: 
    ###  https://lapis.cov-spectrum.org/open/v2/sample/aggregated
    ###  ?dateFrom=2024-01-01&country=USA&division=Virginia&fields=date,nextcladePangoLineage,division
    time.sleep(2)
    base_url = "https://lapis.cov-spectrum.org/open/v2/sample/aggregated"

    headers = {"Accept": "application/json, text/plain, */*", 
           "Accept-Encoding": "gzip, deflate, br"}
    
    form_data = {
##        "host": "Human",
        "dateFrom": "2020-03-01",
        "dateTo": date.today().isoformat(),
        "division": division,
        "country": "USA",
##        "accessKey": "9Cb3CqmrFnVjO3XCxQLO6gUnKPd",
        "fields": "date,nextcladePangoLineage,division",
    }
    
    response = requests.get(base_url, headers = headers, params=form_data)
    try:
        response = json.loads(response.text)
    except Exception as E:
        print(f"problem getting {division}", file=stderr)
        print(f"{response.status_code=}", file=stderr)
#         time.sleep(10)
#         continue
        raise ValueError(E)

    x = pd.DataFrame(response.get("data"))
#     import pdb; pdb.set_trace()
    x.date = pd.to_datetime(x.date)
    x.date = x.date.apply(lambda row: pd.to_datetime(row, format="%Y-%dm-%d").date())
    x=x.rename(columns={"nextcladePangoLineage":"lineage","count":"lineage_count"}).sort_values(by='date',ascending=True)
    
    return x


def get_state_time_series_spectrum_gisaid(division):
    """
    Get aggregate variant information per state
    """
#     print(state, strain)
    time.sleep(2)
    base_url = "https://lapis.cov-spectrum.org/gisaid/v2/sample/aggregated"

    headers = {"Accept": "application/json, text/plain, */*", 
           "Accept-Encoding": "gzip, deflate, br"}
    
    form_data = {
        "host": "Human",
        "dateFrom": "2020-03-01",
        "dateTo": date.today().isoformat(),
        "division": division,
        "country": "USA",
        "accessKey": "9Cb3CqmrFnVjO3XCxQLO6gUnKPd",
        "fields": "date,nextcladePangoLineage,division",
    }
#
#"accessKey":"9Cb3CqmrFnVjO3XCxQLO6gUnKPd",
#"variantQuery":"nextcladePangoLineage:bq.1.1*",    
#"dataVersion": "1666009633",
#     try:
#         response = json.loads(requests.get(base_url, headers = headers, data=form_data).text)[strain]["results"]
#     except:
    response = requests.get(base_url, headers = headers, params=form_data)
    try:
        response = json.loads(response.text)
    except Exception as E:
        print(f"problem getting {division}", file=stderr)
        print(f"{response.status_code=}", file=stderr)
#         time.sleep(10)
#         continue
        raise ValueError(E)

    x = pd.DataFrame(response.get("data"))
#     import pdb; pdb.set_trace()
    x.date = pd.to_datetime(x.date)
    x.date = x.date.apply(lambda row: pd.to_datetime(row, format="%Y-%dm-%d").date())
    x=x.rename(columns={"nextcladePangoLineage":"lineage","count":"lineage_count"}).sort_values(by='date',ascending=True)
    
    return x
    


def get_state_time_series_outbreakinfo(state, represent, strain="B.1.617.2"):
#     print(state, strain)
    result = None
    if type(strain) == str:
        strains=[strain]
    else:
        strains=strain

    strains_query = " OR ".join(strains)

    #import pdb; pdb.set_trace()
    time.sleep(2)
    base_url = "https://api.outbreak.info/genomics/prevalence-by-location"

    headers = {"Accept": "application/json, text/plain, */*", 
           "Accept-Encoding": "gzip, deflate, br",
           "authorization": "Bearer 0ed52bbfb6c79d1fd8e9c6f267f9b6311c885a4c4c6f037d6ab7b3a40d586ad0"}

    _, state_to_state_abbr, stfips_to_state_abbr = proc_state_lookup()

    if state in ["United States", "US", "USA", "ALL"]:
        form_data = {"pangolin_lineage":  strains_query,"location_id": "USA","cumulative": "false"}
    else:
        if len(state) > 2:
            state = state_to_state_abbr[state]
        else:
            state = stfips_to_state_abbr[state]
        form_data = {"pangolin_lineage": strains_query, \
             "location_id": f"USA_US-{state}", \
             "cumulative": "false"
             }
#     try:
#         response = json.loads(requests.get(base_url, headers = headers, data=form_data).text)[strain]["results"]
#     except:

    response = requests.get(base_url, headers = headers, params=form_data)
    #import pdb; pdb.set_trace()
    print(response.request.url)
    #print(response.request.body)
    #print(response.request.headers)

    try:
        print(json.loads(response.text)["results"].keys())
        try:
            response_dict = json.loads(response.text)["results"][strains_query]
            x = pd.DataFrame(response_dict)
            if x.empty:
                raise(KeyError)
            x.date = pd.to_datetime(x.date)
            x.date = x.date.apply(lambda row: pd.to_datetime(row, format="%Y-%dm-%d").date())
            #import pdb; pdb.set_trace()
            x["lineage"]=represent
            if result is None:
                result=x
            else: result=pd.concat([result,x])
        except KeyError:
            if state in ["United States", "US", "USA", "ALL"]:
                print(f"Error! Strain {represent} was not found in US, likely there is a parsing problem or an issue with the request")
            columns = ['date', 'total_count', 'lineage_count', 'total_count_rolling', 'lineage_count_rolling', 'proportion', 'proportion_ci_lower', 'proportion_ci_upper']
            null_df = {col:[] for col in columns}
            x = pd.DataFrame(null_df)
            x["lineage"]=represent

        #import pdb; pdb.set_trace()
        #print("stop here")
    except Exception as E:
        print(f"response code {response.status_code}")
        print(f"num records: {response.text.count('date')}")
#         time.sleep(10)
#         continue
        raise ValueError(E)
    
    return result

def alias_namespace(df, alias_dict):
    """
    take a dictionary of {alias:[other names]} and change the lineage names so that prevalences and uncertainties can be recalculated
    """
    other_test=set([j for i in alias_dict.values() for j in i]+list(alias_dict.keys()))
    df.loc[~df["lineage"].isin(other_test),"lineage"]="Other"
    for k,v in alias_dict.items():
        df["lineage"]=df["lineage"].replace(v,k)
    df=df.groupby(['date','lineage']).agg({'lineage_count': 'sum',}).reset_index()
    df.loc[~df["lineage"].isin(other_test),"lineage"]="Other"
    for k,v in alias_dict.items():
        df["lineage"]=df["lineage"].replace(v,k)
    df=df.groupby(['date','lineage']).agg({'lineage_count': 'sum',}).reset_index()
    return df

def run_spectrum(state_to_stfips):
    state_to_stfips = dict(state_to_stfips)
    states_info=[]
    replace={"District of Columbia":"Washington DC"}
    for r,n in replace.items():
        state_to_stfips[n]=state_to_stfips.pop(r)
    forbidden=[]#["American Samoa", "Guam", "Northern Mariana Islands", "Puerto Rico", "Virgin Islands"]
    state_num=0
    for i,j in state_to_stfips.items():
        if i not in forbidden:
            state_num+=1
            print(f"{state_num}{i}")
            x = get_state_time_series_spectrum(i)
            #x["lineage"]=x.lineage_orig
            #other_test=set([j for i in voc_partition.values() for j in i]+list(voc_partition.keys()))
            #x.loc[~x["lineage"].isin(other_test),"lineage"]="Other"
            #for k,v in voc_partition.items():
            #    x["lineage"]=x["lineage"].replace(v,k)
            #x=x.groupby(['date','lineage']).agg({'lineage_count': 'sum',}).reset_index()
            #x=decorate_prevalence(x)
            x["fips"]=j #x['division'].map(state_to_stfips)
            states_info.append(x)
    states_table=pd.concat(states_info)
    us_table = states_table.groupby(['date','lineage']).agg({'lineage_count': 'sum'}).reset_index()
    us_table["fips"]="US"
    us_table=decorate_prevalence(us_table)
    results=pd.concat([states_table,us_table]).sort_values(by=['fips','lineage','date'],ascending=True)
    return results

def run_outbreak(states):
    dfs = []
    for state in states:
        print(state)
        for k,v in voc_partition.items():
            data = get_state_time_series_outbreakinfo(state, represent=k, strain=list(v))
            if data is None or data.empty: continue
            data["fips"] = state
            data["lineage"] = k
            dfs.append(data)
    return pd.concat(dfs)

@app.command()
def main(
    st_lookup_csv: Annotated[str, typer.Option("--st-lookup-csv", "--st_lookup_csv", help="State, ST, fips csv path")] = DEFAULT_ST_LOOKUP,
    us_states: Annotated[str, typer.Option("--us-states", "--us_states", help="(comma-separated list of state abbreviation(s))")] = None,
    outdir: Annotated[str, typer.Option(help="output directory")] = None,
    config: Annotated[str, typer.Option(help="json config file path")] = None,
):
    """
    VOCs for Omicron updated by Bryan on Sept 8th using "editors choice" from: https://cov-spectrum.org/explore/United%20States/AllSamples/Past6M

        dict = tribble(~"API Field", ~Documentation,
                    "date", "Sequence collection date, in YYYY-MM-DD format",
                    "lineage", "Pango lineage",
                    "lineage_count", "Total number of samples on a given day assigned to the Pango lineage",
                    "lineage_count_rolling", "7 day rolling average of samples assigned to the Pango lineage on that day",
                    "prevalence", "Estimated prevalence of the variant on that day",
                    "prevalence_rolling", "7 day rolling average estimate of prevalence of the variant on that day",
                    "proportion", "Estimated prevalence of a variant: lineage_count_rolling / total_count_rolling",
                    "proportion_ci_lower", "95% confidence interval lower bound of estimated prevalence of a variant, calculated using Jeffrey's interval",
                    "proportion_ci_upper", "95% confidence interval upper bound of estimated prevalence of a variant, calculated using Jeffrey's interval",
                    "total_count", "Total number of samples sequenced on a given day",
                    "total_count_rolling", "7 day rolling average of total samples sequenced on that day"
                    )
    """
    cfg = dict()
    if config is not None:
        config_path = Path(config)
        if config_path.exists():
            with config_path.open() as fh:
                cfg = json.load(fh)
    config = cfg

    if outdir:
        config["outdir"] = outdir
    else:
        config.setdefault("outdir", DEFAULT_OUTDIR)

    if us_states:
        config["us_states"] = us_states.split(",")
    else:
        config.setdefault("us_states", ["VA"])


    outdir = config["outdir"]
    us_states = [s.upper() for s in config["us_states"]]
    print(f"{outdir = }")
    print(f"{us_states = }")

    namer=Aliasor()
    namer.enable_expansion()

    #instead of prefixes check for proper subsets of expansions, if they exclude them all
    voc_partition = namer.partition_focus(vocs,remove_self=False)
    #voc_dependence=namer.map_dependent(vocs)

    outdir_path = Path(outdir)
    outdir_path.mkdir(exist_ok=True, parents=True)

    query_log_path = outdir_path / "query_log.txt"
    query_log_path.open("w").write(json.dumps({k:",".join(v) for k,v in voc_partition.items()}, indent=4, separators=(',', ':')))

    state_to_stfips, _, _ = proc_state_lookup(st_lookup_csv)

    results=run_spectrum(state_to_stfips)
    csv_path = outdir_path / "outbreak_info_variants_states_long.csv"

    results.to_csv(str(csv_path), index=False)

if __name__ == "__main__":
    app()
