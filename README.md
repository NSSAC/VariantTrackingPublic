# Variant Tracking from Public Repositories
This analytic container pulls the most recent variant prevalences by querying [CoV-spectrum](https://cov-spectrum.org/explore/United%20States/AllSamples/Past6M)
through API calls for the US and all states, and stores a large dataset of all variants, all states, and all dates.  Using this data structure visualizations and 
forecasts on future variant prevalences are produced 


### Situational Updates
Visualizations and summarized data are produced that report on the current state of publicly reported data.  These visualizations are done at the whole contry level,
as well as at a state level.  Both line plots as well as normalized stackplots are currently implemented
![download](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/9a59fdb6-75c9-4b84-9268-36ad1b897ad4)


![download](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/e570bbea-2381-4064-b991-fa172ea3362c)


### Predicted Variant Prevalence
Visualizations and data are produced by this container for short term forecasts of variant prevalence.
![download](https://github.com/NSSAC/VariantTrackingPublic/assets/1503504/4bea41d9-00d6-4c12-b965-1c75f7254661)



### Development notes
To further develop on this container, make the changes and the check it back into the repository.

1. git add and git commit major changes.
2. push origin the remote
3. git tag v0.1.xx (next one up from last current, for major changes update to next major.minor version)
4. git push origin v0.1.xx (this triggers the build on the repository)

Under the "Actions" tab above you can track the progress on the automatic build of the container or receive any errors
Once built to test out locally you can pull the container and then execute commands in it:

Pull the container (uses the docker protocol):  
```
apptainer pull docker://ghcr.io/nssac/varianttrackingpublic:0.1
```
Then you can run it.  The --bind optiong provides a path to a local folder that can be written to.  You can also use this to over-ride the containers copies of code so you can update a local copy of the code but execute it within the container (eg saving the building and downloading of the container each time).
```
apptainer run --bind=scif/apps/VariantTrackingPublic/lib:/scif/apps/VariantTrackingPublic/lib \--bind=scif/data:/scif/data varianttrackingpublic_0.1.sif run VTP_plot_variant
```
