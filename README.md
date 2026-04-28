# UAV Building Footprint Extraction

Building extraction workflow for multispectral UAV imagery, from coarse segmentation through binary-mask refinement and polygon vectorization.

## Highlights

- Builds a coarse building mask from RGB/NIR features and k-means clustering.
- Refines masks with probabilistic foreground/background terms and smoothness regularization.
- Converts refined masks into simplified polygon footprints.
- Includes sample masks and an overlay visualization for quick inspection.

## Repository Layout

- `01_segmentation.py` - feature extraction, clustering, and coarse-mask generation.
- `02_refinement.py` - binary MRF-style mask refinement.
- `03_vectorization.py` - contour extraction and polygon overlay generation.
- `data/` - source image, labels, masks, and example overlay output.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python 01_segmentation.py
python 02_refinement.py
python 03_vectorization.py
```

