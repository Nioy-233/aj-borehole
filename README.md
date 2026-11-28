# AJ Borehole

This package reconstructs cylindrical wall panoramas from forward-looking borehole videos using image observations. It verifies the visible wall, unwraps the cylindrical image, estimates visual advance, selects frames with common visible support, and aligns and blends the strips.

## Install

Use Python 3.11 or later. The manuscript environment used Python 3.12.13, NumPy 2.4.4, and OpenCV 4.13.0.92. To match those dependency versions, run these commands from the repository root in a virtual environment.

```sh
python -m pip install "numpy==2.4.4" "opencv-python==4.13.0.92"
python -m pip install .
```

## Reproduce the examples

The two forward-looking clips contain 96 and 68 field frames at 25 frames/s. The device depth overlay was covered before lossless re-encoding. Each clip retains its native 384 × 288 dimensions and frame order.

```sh
python -m aj_borehole reconstruct examples/field_clip_01.mkv --out results --variants B0,FULL
python -m aj_borehole reconstruct examples/field_clip_02.mkv --out results --variants B0,FULL
```

`B0` runs baseline fusion. `FULL` adds seam refinement, two-pass brightness alignment, and feathering. By default, the selector uses three-strip common support. To run the pairwise selector, add `--selection pairwise`. You can also pass your own forward-looking video segment in acquisition order.

Each run records the input digest, configuration, frame-level observations, and block ranges in `reconstruction.json`. Each reconstructed block has a panorama, an observed-pixel mask, and a seam table for each requested variant. Frame indices are zero-based. Panorama rows run from deep to shallow. Intervals with no usable overlap separate the blocks.

Compare `pano.png`, `mask.png`, and `seams.json` with the files for the corresponding clip and variant under [`examples/reference/`](examples/reference/). [`examples/expected.json`](examples/expected.json) gives the reference dimensions, seam counts, and horizontal-band counts. [`SHA256SUMS`](SHA256SUMS) gives the file checksums. Recomputing the study's five-borehole statistics requires the complete study recordings, which are subject to access restrictions.

## Version

Version 1.0.1 contains the axial-placement correction used for the recomputation of Figures 6 and 8 in the manuscript. The corrected `src/aj_borehole/seam_refine.py` has SHA-256 `f91a5191243fa87a13ca2449bc4e5c1d3a97f81702741fc65ca4f3a2acff3c1c` with LF line endings.

## License

The software is released under the [MIT License](LICENSE). The example videos and reference results are provided for reproducibility and are outside the scope of this software license.
