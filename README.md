# iEC: integrated effective connectivity

[![tests](https://github.com/youngwisely/integrated-ec/actions/workflows/tests.yml/badge.svg)](https://github.com/youngwisely/integrated-ec/actions/workflows/tests.yml)

fMRI's standard connectivity maps, structural and functional, have no direction, so they cannot show which way signals
flow between areas or where each area ranks in the signal flow hierarchy. iEC estimates directed connectivity from
each person's regional fMRI time series alone, and the estimates are averaged into a group matrix. The many algorithms
that estimate direction from fMRI fall into two families, dynamical systems and graphical models, and each family
captures a part of the connectivity that the other misses. iEC is therefore not one more algorithm but the framework
that unites the two families, with their ratio fitted to data. It was validated against macaque tract-tracing, and its
hierarchy follows the cortex's anatomical ordering.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/youngwisely/integrated-ec/main/docs/img/hero_dark.png">
  <img alt="Four panels, left to right. Two families of algorithms that estimate direction: dynamical systems (ridge VAR), whose dense estimate captures the many weak connections, and graphical models (FASK), whose sparse estimate captures the few strong ones. iEC unites both, shown as the group iEC of the left hemisphere, amplifying and suppressive connections. Connections to levels: upward connections amplify and downward ones suppress, so each connection is fitted by the target's level minus the source's, on the strongest 15%. The signal flow hierarchy on the left hemisphere, from primary sensory to paralimbic cortex." src="https://raw.githubusercontent.com/youngwisely/integrated-ec/main/docs/img/hero_light.png">
</picture>

It accompanies the paper: Oh Y, Ann Y, Lee J-J, Ito T, Froudist-Walsh S, Paquola C, Milham M, Spreng RN, Margulies D,
Bernhardt B, Woo C-W, Hong S-J. State-dependent signal flow hierarchy in the human cerebral cortex. Nature
Neuroscience (2026). [doi:10.1038/s41593-026-02389-8](https://doi.org/10.1038/s41593-026-02389-8)

The paper compared nine algorithms from the two families. To run all nine, use their MATLAB and Java code in the
paper's repository, [COMBINE-SKKU/SignalFlow_Hierarchy](https://github.com/COMBINE-SKKU/SignalFlow_Hierarchy), in the
folder [`ec_algorithms`](https://github.com/COMBINE-SKKU/SignalFlow_Hierarchy/tree/master/ec_algorithms).

Interactive introduction: https://youngwisely.github.io/integrated-ec/

## Install

    pip install "integrated-ec[plot]"

Python 3.9 or later. The `[plot]` extra adds matplotlib, surfplot and neuromaps for drawing on the cortex, and
`[cifti]` adds nibabel for reading CIFTI files. Drop `[plot]` for the package alone, which needs only numpy and scipy.

## One hierarchy in every shipped parcellation

Group hierarchies from resting HCP data (220 people) ship for HCP-MMP1.0, Schaefer 200 and 400, and Gordon 333:
`iec.datasets.fetch_hierarchy("mmp360")`. Download the table for your parcellation:
[HCP-MMP1.0](https://github.com/youngwisely/integrated-ec/blob/main/src/iec/data/maps/mmp360_rest.tsv),
[Schaefer 200](https://github.com/youngwisely/integrated-ec/blob/main/src/iec/data/maps/schaefer200_rest.tsv),
[Schaefer 400](https://github.com/youngwisely/integrated-ec/blob/main/src/iec/data/maps/schaefer400_rest.tsv),
[Gordon 333](https://github.com/youngwisely/integrated-ec/blob/main/src/iec/data/maps/gordon333_rest.tsv).
The hierarchy follows cortical type in each of them: the less laminated the cortex, the higher it ranks, with
dysgranular and agranular cortex at the top.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/youngwisely/integrated-ec/main/docs/img/parcellations_dark.png">
  <img alt="The cortical-type map beside the group iEC hierarchy of the four shipped parcellations, left hemisphere. In every map, dysgranular and agranular cortex rank highest." src="https://raw.githubusercontent.com/youngwisely/integrated-ec/main/docs/img/parcellations_light.png">
</picture>

Regions keep the atlas file's key order: HCP-MMP1.0 runs right hemisphere first, the others left first. Split
hemispheres by the `hemisphere` entry that comes with every map.

Draw it on the cortex:

```python
import numpy as np
from neuromaps.datasets import fetch_fslr
from surfplot import Plot
import iec

h = iec.datasets.fetch_hierarchy('mmp360')                 # names, level, hemisphere
area = iec.datasets.load_mmp360_vertices()['left']         # each left vertex's HCP-MMP1.0 area, 0 on the medial wall
on_cortex = np.where(area > 0, h['level'][area - 1] + 1e-3, 0)   # V1 is at 0, and zeros are left blank
surface = str(fetch_fslr()['veryinflated'][0])             # left hemisphere, fs_LR 32k (downloaded once)
plot = Plot(surface, layout='row', views=['lateral', 'medial'], size=(1200, 450), zoom=1.3)
plot.add_layer(on_cortex, cmap='viridis')
plot.build().savefig('hierarchy.png', dpi=300)
```

## Compare it with your own map

```python
import numpy as np
from scipy.stats import spearmanr
import iec

h = iec.datasets.fetch_hierarchy('schaefer400')
c = iec.datasets.fetch_centroids('schaefer400')            # parcel centroids on the sphere, for the spin test
my_map = c['centroids'][:, 1]                              # a stand-in. Put your map here, in the order of h['names']

ok = np.isfinite(h['level']) & np.isfinite(my_map)         # regions with a level and a value in your map
level, my_map = h['level'][ok], my_map[ok]
rho = spearmanr(my_map, level)[0]
spins = iec.nulls.spin_permutations(c['centroids'][ok], c['hemisphere'][ok], n=1000, seed=0)
null = np.array([spearmanr(my_map, level[s])[0] for s in spins])
p_spin = (1 + np.sum(np.abs(null) >= abs(rho))) / (1 + len(null))
```

## iEC from your own data

```python
import numpy as np
import iec

# The paper's group iEC, released with the package, gives the published hierarchy
C = iec.datasets.load_paper_iec()                  # 360 HCP-MMP1.0 areas, right hemisphere first
levels = iec.hierarchy_levels(C, zero=(0, 180))    # both V1s at 0, as the paper reads it

# Your own group: one estimate per person, then the group and its hierarchy.
# The list holds the one scan that ships with the package. Put your own people in it.
ex = iec.datasets.load_hcp_example()               # one HCP person's resting scan, two runs
people = [(np.vstack(ex['runs']), [len(r) for r in ex['runs']])]    # per person: time x areas, and the run lengths
outs = [iec.iec_person(X, runs=lengths, seed=i, n_sub=20) for i, (X, lengths) in enumerate(people)]   # drop n_sub=20 for the paper's 100
g = iec.iec_group(outs)
levels = iec.hierarchy_levels(g['iec'], atlas='mmp360')   # both V1s at 0, as the paper reads it
```

Each matrix has targets in rows and sources in columns. Each person's estimate is a step toward the group: the group
iEC and its hierarchy are what the paper validated. The
[user guide](https://github.com/youngwisely/integrated-ec/blob/main/docs/user-guide.md) starts from your own CIFTI
files, and [why two estimators](https://github.com/youngwisely/integrated-ec/blob/main/docs/why-two-estimators.md)
explains what each one does.

We recommend the HCP S1200 ICA-FIX release (`hp2000_clean`), or the HCP minimal pipeline for other data, with no
further filtering, global signal regression or deleted frames.

## How to cite

Please cite the paper above and, for FASK, Sanchez-Romero et al. 2019. `CITATION.cff` has both.

## Licence

MIT; see `LICENSE`. The example data in `src/iec/data/examples/` come from the Human Connectome Project (WU-Minn
Consortium) and are under HCP's Open Access Data Use Terms.
