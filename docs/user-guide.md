# User guide

The [README](../README.md) shows the shipped hierarchy, how to plot it and how to compare it with a map of your own.
This guide is for the step after that: iEC and its hierarchy from your own scans.

## Preprocessing

We recommend the HCP S1200 ICA-FIX release (`hp2000_clean`), or the HCP minimal pipeline for other data, with no
further filtering, global signal regression or deleted frames. A lag-1 VAR reads direction from the fast fluctuations
a low-pass removes, FASK needs the skew a band-pass erases (Ramsey, Sanchez-Romero & Glymour 2014, NeuroImage
84:986-1006), and deleting frames joins lag pairs across the gaps. If you need a high-pass, a gentle one such as FSL's
`-bptf` keeps the skew. For motion, exclude whole runs or people, never single frames. Other pipelines run as well.

## From your scans to the hierarchy

`iec` works on parcel time series (time x regions). `parcellate_run` builds them from HCP-style CIFTI files, which
needs nibabel:

```sh
pip install "integrated-ec[cifti]"
```

```python
import numpy as np
import iec
from iec.prepare import parcellate_run, series_tr

people = [['sub01_REST1_LR.dtseries.nii', 'sub01_REST1_RL.dtseries.nii'],   # one list of CIFTI runs per person
          ['sub02_REST1_LR.dtseries.nii', 'sub02_REST1_RL.dtseries.nii']]
dlabel = 'atlas.dlabel.nii'   # your parcellation's CIFTI label file, which you supply
atlas = 'mmp360'              # the same parcellation by name, or 'schaefer200', 'schaefer400', 'gordon333'

outs = []
for i, run_files in enumerate(people):
    runs = [parcellate_run(f, dlabel)[0] for f in run_files]   # cortex only
    X, lengths = np.vstack(runs), [len(r) for r in runs]
    out = iec.iec_person(X, runs=lengths, seed=i)              # the run lengths, and a seed of their own
    v = iec.check_input(X, tr=series_tr(run_files[0]), runs=lengths, var=out['var'], fask=out['fask'],
                        residuals=out['residual_shape'], atlas=atlas, split=True)
    print(v['preprocessing'], v['differs'], out['notes'])      # how this person's data differ from the HCP data
    outs.append(out)

g = iec.iec_group(outs)                                        # the group iEC, targets x sources
levels = iec.hierarchy_levels(g['iec'], atlas=atlas)           # one level per region, V1 at 0 as the paper reads it
```

- **The series.** Build them with `parcellate_run`, or with `iec.parcel_series(data, labels)` on arrays you already
  have. The VAR's ridge assumes their scale, and series z-scored per region or in percent signal change alter the
  VAR's direction.
- **The dlabel.** It may hold the cortex alone (the Glasser file as released) or the cortex and subcortex;
  `parcellate_run` matches the cortex by hemisphere and vertex. The shipped HCP-MMP1.0 maps were made with the file
  named in `iec.datasets.fetch_hierarchy('mmp360')['meta']['atlas_file']`; Glasser files from other releases draw
  slightly different borders.
- **Region order.** Parcels come out in the atlas's key order: HCP-MMP1.0 runs right first (index 0 is R_V1, 180 is
  L_V1), Schaefer left first, Gordon 333 161 left then 172 right. Match other sources by region name.
- **The check.** `check_input` reports how your input differs from the HCP data the defaults come from, and never
  stops a run. `preprocessing` lists the differences that change the estimate, and `differs` the rest.
- **Run time.** FASK takes most of a person's time. `workers=` spreads it over processes with the same result, from a
  script or a notebook, and the `[fast]` extra (numba) runs it faster with the same graphs.

Each function's docstring gives its settings. Why iEC unites a VAR and FASK is in
[why-two-estimators.md](why-two-estimators.md).
