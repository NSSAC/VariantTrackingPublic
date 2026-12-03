# Variant Tracking from Public Repositories (`VTP`)

This analytic pipeline queries public genomic surveillance repositories via [CoV-Spectrum / LAPIS](https://cov-spectrum.org/explore/United%20States/AllSamples/Past6M) for the United States and all 50 states, selects an ancestor-folded variant watchlist using **Contour-Regularized Variant List Optimization (`VLOpt`)**, and generates situational prevalence plots and short-term multinomial logistic forecasts.

### Situational Updates & Short-Term Forecasts
Both smoothed line plots (Savitzky–Golay and 7-day rolling) and normalized stacked area plots are generated at national (`US`), individual state (`VA`, `GA`, etc.), 50-state grid (`US_GRID`), and HHS regional (`HHS_GRID`) levels, alongside short-term logistic prevalence projections:

![Situational stackplot](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/667cf91b-b734-4c98-8330-43ac8013d96c)

![Situational lines](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/e570bbea-2381-4064-b991-fa172ea3362c)

![Short-term forecast](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/4bea41d9-00d6-4c12-b965-1c75f7254661)

---

## Variant Selection & Run Modes (`variant_plotting.py`)

`variant_plotting.py` supports three variant-selection modes via `--user-var-list`:

| Mode (`--user-var-list`) | Description | Key Tuning Flags |
| :--- | :--- | :--- |
| **`Auto`** *(default)* | Runs **Contour-Regularized `VLOpt`** over a trailing lookback window to select up to $K_{\max}$ epidemiologically distinct variants and fold all unmonitored descendants into their nearest selected ancestor (or `other`). | `--num-opt-variants 12` (max variants)<br>`--vlopt-slot-cost 0.004` (`>0` enables dynamic right-sizing; `0` forces exact fixed size)<br>`--vlopt-window-weeks 12` (contour lookback) |
| **Comma-separated list** *(e.g. `LP.8.1,NB.1.8.1,XFG`)* | **`User_Provided`** mode: tracks the exact user-specified Pango lineages and folds circulating descendants upward along the Pango DAG into those lineages (or `other`). | `--user-var-list LP.8.1,NB.1.8.1,XFG` |
| **`Legacy`** | Reproduces historical static reference panels (`Omicron` focus panel and multi-era `Combined` panel). | `--user-var-list Legacy` |

### Common Geographic & Temporal Flags
* **`--us-states`**: Comma-separated target views to render—supports 2-letter state codes (`VA`, `MD`, `CA`), `US` (national plot), `US_GRID` (all-state cartogram grid), and `HHS_GRID` (10 HHS regions).
* **`--last-date YYYY-MM-DD`**: Truncates observations after `YYYY-MM-DD` for retrospective analyses or trimming recent submission-lag tails (defaults to today).
* **`--num-weeks-to-plot`**: Width of the plotted x-axis window in weeks prior to `--last-date` (default: `26`).
* **`--config path/to/config.json`**: Optional JSON config file overriding CLI defaults (omitted by default).

---

## Option A: Running Directly with Python (Without Apptainer)

You can run both the CoV-Spectrum data pull (`pull_strain_data.py`) and the `VLOpt` + plotting pipeline (`variant_plotting.py`) directly in a Python $\ge 3.11$ environment:

```bash
pip install numpy pandas scipy networkx click more-itertools pyarrow pandera h5py requests scikit-learn matplotlib statsmodels typer typer-config
pip install git+https://github.com/aswarren/pango_aliasor.git
pip install git+https://github.com/NSSAC/variant-list-optimizer.git

# 1. Pull latest US & state lineage counts from CoV-Spectrum into ./data
python vtp/apps/VTP_pull/bin/pull_strain_data.py --outdir ./data

# 2a. Run Contour VLOpt ('Auto' default) on a high-surveillance showcase window (H1 2024 JN.1 -> KP.2/KP.3/LB.1)
python vtp/apps/VTP_plot_variant/bin/variant_plotting.py \
    --indir ./data \
    --outdir ./output_2024h1 \
    --us-states VA,US,US_GRID \
    --last-date 2024-07-01 \
    --num-opt-variants 12

# 2b. Or omit --last-date to run up to the latest available surveillance date
python vtp/apps/VTP_plot_variant/bin/variant_plotting.py \
    --indir ./data \
    --outdir ./output_latest \
    --us-states VA,US,US_GRID \
    --num-opt-variants 12
```

Key outputs written to `--outdir`:
* `auto_selected_variants_summary.csv` & `auto_selected_variants.json` — Selected `VLOpt` watchlist, 4-week folded shares, and full lineage $\to$ ancestor folding map.
* `auto_variants.csv` — Daily ancestor-folded sequence counts by location.
* `*_ground_truth_{rolling,savgol}_{lines,stackplot}_Auto.png` — Smoothed prevalence line and stack plots.
* `*_predictions_{lines,stackplot}_Auto.png` & `*_predicted_variants_Auto.csv` — Short-term logistic prevalence forecasts.

---

## Option B: Running via Apptainer (`0.15.0+`)

Pull the prebuilt container:
```bash
apptainer pull docker://ghcr.io/nssac/varianttrackingpublic:0.15.1
```

Run in default `Auto` (Contour `VLOpt`) mode—note that `VTP_pull` automatically skips re-downloading if `output/VTP_pull/outbreak_info_variants_states_long.csv` is already present and $<7$ days old:
```bash
mkdir -p output
# Showcase high-surveillance H1 2024 transition (--last-date 2024-07-01), or omit --last-date for latest data:
apptainer run --bind=output:/scif/data varianttrackingpublic_0.15.1.sif \
    run VTP_plot_variant --us-states VA,US,US_GRID --last-date 2024-07-01 --num-opt-variants 12
```

Override with a manual comma-separated variant list:
```bash
apptainer run --bind=output:/scif/data varianttrackingpublic_0.15.1.sif \
    run VTP_plot_variant --us-states VA,GA --user-var-list LP.8.1,NB.1.8.1,XFG,XEC,KP.3.1.1
```

Test local script edits inside the container without rebuilding:
```bash
apptainer run \
    --bind=vtp/apps/VTP_plot_variant/bin:/scif/apps/VTP_plot_variant/bin \
    --bind=output:/scif/data \
    varianttrackingpublic_0.15.1.sif \
    run VTP_plot_variant --us-states VA,US --num-opt-variants 12
```

---

## Development & Container Release Notes

1. Commit changes to [VariantTrackingPublic.scif](VariantTrackingPublic.scif), [config.json](config.json), and `vtp/apps/`.
2. Bump `"version"` in [config.json](config.json).
3. Push `main` and push a matching semver tag to trigger `.github/workflows/build_docker.yml`:
   ```bash
   git push origin main
   git tag v0.15.1
   git push origin v0.15.1
   ```
