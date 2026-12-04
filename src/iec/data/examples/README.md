# Example data

`hcp_mmp360_rest1_example.npz` is one HCP young adult's resting scan, for the worked example
(`iec.datasets.load_hcp_example`). `mmp360_fslr32k_vertices.npz` says which HCP-MMP1.0 area
each vertex of the fs_LR 32k surfaces belongs to (`iec.datasets.load_mmp360_vertices`), for drawing area values on the
cortex; it comes from the HCP-MMP1.0 label file (Glasser et al. 2016, Nature 536:171-178, doi:10.1038/nature18933).

- **What it holds.** Both REST1 runs (LR and RL phase encoding), 1,200 frames each at TR 0.72 s, from the HCP S1200
  release as distributed: ICA-FIX cleaned, MSMAll registration, no further processing. Each of the 360 HCP-MMP1.0 areas
  (Glasser et al. 2016) is the mean of its grayordinates after each grayordinate was z-scored within its run (the
  `iec.prepare.parcel_series` default), and the area series is not z-scored again. Right hemisphere first. Stored as float32.
- **The person.** Drawn at random from a quality-controlled rest cohort (complete rest scans, no QC issue codes B or C,
  low head motion). No subject ID is kept in the file or in this repository.
- **Terms.** Derived from Human Connectome Project data (WU-Minn Consortium), under HCP's Open Access Data Use
  Terms (https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms).
