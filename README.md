# Variant Tracking from Public Repositories
This analytic container pulls the most recent variant prevalences by querying [CoV-spectrum](https://cov-spectrum.org/explore/United%20States/AllSamples/Past6M)
through API calls for the US and all states, and stores a large dataset of all variants, all states, and all dates.  Using this data structure visualizations and 
forecasts on future variant prevalences are produced 


### Situational Updates
Visualizations and summarized data are produced that report on the current state of publicly reported data.  These visualizations are done at the whole contry level,
as well as at a state level.  Both line plots as well as normalized stackplots are currently implemented
![download](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/667cf91b-b734-4c98-8330-43ac8013d96c)

![download](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/e570bbea-2381-4064-b991-fa172ea3362c)


### Predicted Variant Prevalence
Visualizations and data are produced by this container for short term forecasts of variant prevalence.
![download](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/4bea41d9-00d6-4c12-b965-1c75f7254661)



### Running Directly with Python (Without Apptainer)

You can also run data pulling, Contour-Regularized `VLOpt` selection, and prevalence/forecast plotting directly from a Python >=3.11 environment:

```bash
pip install numpy pandas scipy networkx click more-itertools pyarrow pandera h5py requests scikit-learn matplotlib statsmodels typer typer-config
pip install git+https://github.com/aswarren/pango_aliasor.git
pip install git+https://github.com/NSSAC/variant-list-optimizer.git

# 1. Pull latest US & state lineage counts from CoV-Spectrum into ./data
python scif/apps/VTP_pull/bin/pull_strain_data.py --outdir ./data

# 2. Run Contour VLOpt ('Auto' default) and generate prevalence & forecast plots in ./output
python scif/apps/VTP_plot_variant/bin/variant_plotting.py --indir ./data --outdir ./output --us_states VA,US,US_GRID --num_opt_variants 12
```

### Development notes
To further develop on this container, make the changes and the check it back into the repository.

1. git add and git commit major changes.
2. Don't forget to update the version in the config.json
3. push origin the remote
4. git tag v0.1.n (vmajor.minor.patch; major: breaking changes to the interface, minor: added features, patch: bug fixes)
5. git push origin v0.1.n (this triggers the build on the repository)

Under the "Actions" tab above you can track the progress on the automatic build of the container or receive any errors
Once built to test out locally you can pull the container and then execute commands in it:

Pull the container (uses the docker protocol):  
```
apptainer pull docker://ghcr.io/nssac/varianttrackingpublic:0.4
```
Then you can run it.  The --bind option provides a path to a local folder that can be written to.  You can also use this to over-ride the containers copies of code so you can update a local copy of the code but execute it within the container (eg saving the building and downloading of the container each time).
```
mkdir -p output
apptainer run --bind=output:/scif/data varianttrackingpublic_0.4.sif run VTP_plot_variant
```

You can test local changes to scripts, in the context of the container provisions,
by cloning this repository and taking advantage of the fact that apptainer will
implicitly bind in your current directory. E.g.:
```
git clone https://github.com/NSSAC/VariantTrackingPublic.git
cd VariantTrackingPublic
apptainer pull docker://ghcr.io/nssac/varianttrackingpublic:0.4
mkdir -p output
apptainer shell --bind=output:/scif/data varianttrackingpublic_0.4.sif
pushd scif/apps/VTP_plot_variant/bin
# edit variant_plotting.py
# run it
./variant_plotting.py
popd
ls output
# VTP_plot_variant  VTP_pull
exit
```

From command line on Rivanna directly (uses `--user_var_list Auto` with Contour-Regularized VLOpt by default):
```
apptainer run --bind=output:/scif/data varianttrackingpublic_0.15.0.sif run VTP_plot_variant --us_states VA,US --num_opt_variants 12
```
or overriding with a manual comma-separated variant list:
```
apptainer run --bind=scif/apps/VTP_plot_variant/bin:/scif/apps/VTP_plot_variant/bin --bind=output:/scif/data varianttrackingpublic_0.15.0.sif run VTP_plot_variant --us_states VA,GA --user_var_list LP.8.1,XFC,XEC,LF.7.7.2,LF.7,MC.10.1,LB.1.3.1,KP.3.1.1,XEC.4,PA.1,LF.7.7.1,NB.1.8
```

For debugging you can shell into the container and execute scripts directly
Shelling in:
```
apptainer run --bind .:/local --bind=scif/apps/VTP_plot_variant/bin:/scif/appsbin --bind=output:/scif/data varianttrackingpublic_0.7.sif shell VTP_plot_variant
```
and exectuting inside
```
Apptainer> /scif/apps/VTP_plot_variant/bin/variant_plotting.py --config /local/vtp_config.json
```

Make sure to commit and push any working updates to Github (including corresponding changes to the
[app recipe](VariantTrackingPublic.scif) and the Sciduct [config.json](config.json) file.
