# Changelog

## 1.0.1

- `workers > 1` no longer stalls when the calling script has no `if __name__ == "__main__":` guard. On macOS and
  Windows the worker processes re-imported the script and re-ran its body, and under Python 3.9 the run never
  returned; they now start without the script and give the result of `workers=1`.
- `parcellate_run` takes a dlabel that holds the cortex alone, such as the Glasser file as released, with a
  dtseries that also holds the subcortex. The cortex is matched by hemisphere and vertex; meshes of different sizes
  still raise.

## 1.0.0

First version: the group iEC from regional fMRI time series (`iec_person`, `iec_group`), its signal flow hierarchy
(`hierarchy_levels`), the group iEC and hierarchy maps released with the paper (`iec.datasets`), and a check of your
input against the data the defaults come from (`check_input`).
