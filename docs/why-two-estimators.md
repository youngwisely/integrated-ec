# Why two estimators

FC is symmetric, so it cannot say which way a connection runs. iEC gives each connection a direction by adding two
estimators of direction, a ridge VAR(1) and FASK, at the paper's ratio. This page explains why iEC takes two, what each
one does, what hierarchy they give and where the ratio comes from.

## What the paper found

Algorithms that estimate direction come in two families. Dynamical-systems methods infer direction from how past
activity predicts future activity. Graphical-model methods infer it from activity at the same moment (Oh et al. 2026,
Fig. 1a).

The paper compared nine algorithms from the two families against macaque tract tracing (FLN, the fraction of labelled
neurons): rDCM, the VAR and Granger causality (MVGC) from the first family, and FASK, CCD, BOSS, LiNGAM, GRaSP and
Patel's tau from the second. Fitted as a weighted sum of the nine, only the VAR, LiNGAM and FASK contributed strongly
(Fig. 2b), and they captured different connections: FASK and LiNGAM the few strong ones, and the VAR the weaker ones,
more than half of all connections (Fig. 2d). The mix beat the best single algorithm, at a median correlation of 0.60
against 0.52 (Fig. 2c).

In human data, which left out Granger causality, the mix of the VAR and FASK alone fitted better than the mix of all
the algorithms (P = 0.013, Fig. 3c). iEC is these two, one from each family.

## What each estimator does

The ridge VAR regresses each frame on the one before it, for all regions at once, so every connection gets a weight,
the many weak ones included. FASK keeps a pair of regions only if their same-time dependence survives conditioning on
the other regions, which leaves the strongest direct connections, and orients each from the skewness of the two signals
(Sanchez-Romero et al. 2019). So the input should keep its skew ([user guide](user-guide.md#preprocessing)).

The two do different jobs in the group iEC. The VAR gives every connection a value, so it carries the many weak
connections. FASK keeps few connections, the strongest direct ones. In the HCP-MMP1.0 group iEC of `fetch_group_iec`,
all 3,007 of FASK's connections fall among the strongest 15% of connections (19,386 of 129,240), the ones the hierarchy
reads, and make up 16% of them. The other 84% carry the VAR part alone, and FASK reorders the hierarchy on the connections
it keeps.

## What the hierarchy shows

From the directions comes a hierarchy of where signals flow. In the paper that hierarchy runs from primary sensory and
motor cortex at the bottom to paralimbic cortex (insula, anterior cingulate and parahippocampal cortex) at the top, and
it follows cortical type and myelin, rising as the granular layers thin and myelin falls. The FC gradient puts the
default-mode network at the top instead (Oh et al. 2026).

## Where the weights come from

The weighted sum of the two is empirical. The paper chose the mix by fit in human data, separately from the macaque
comparison above: `iEC = G (w_VAR VAR + w_FASK FASK)`, each matrix first scaled to a common unit. The mix is the one
under which a noise-driven Hopf network coupled by the iEC reproduces resting HCP functional connectivity (FC) and its
fluctuations over time (FCD): w_VAR = 0.293, w_FASK = 0.707, G = 7.17 (`iec.recipe('hcp_rest_mmp360')`). The hierarchy
readout cancels G, so the mix is one number, the VAR's share. `iec.weight_sensitivity` reports how far your hierarchy
moves across VAR shares.

The weights hold only in the paper's units. The published iEC is exactly 2.0987 VAR + 5.0713 FASK (the same mix with G
folded in), each matrix scaled to 0.1 at its largest entry. A weight is not a share of the iEC: FASK keeps few
connections, and its share of the iEC is far smaller than its weight of 0.71.

## References

- Oh Y et al. State-dependent signal flow hierarchy in the human cerebral cortex. Nature Neuroscience (2026). [doi:10.1038/s41593-026-02389-8](https://doi.org/10.1038/s41593-026-02389-8)
- Sanchez-Romero R, Ramsey JD, Zhang K, Glymour MRK, Huang B, Glymour C. Estimating feedforward and feedback effective
  connections from fMRI time series: Assessments of statistical methods. Network Neuroscience 3(2):274-306 (2019). [doi:10.1162/netn_a_00061](https://doi.org/10.1162/netn_a_00061)
