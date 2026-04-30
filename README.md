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

## Result screenshots

![uav-building-footprint-extraction result screenshot](docs/results/result-screenshot.png)

Initial mask, refined mask, and final polygon overlay for the UAV mosaic example.


## What this demonstrates

- A staged segmentation, refinement, and vectorization pipeline for building footprints.
- Visual artifacts that expose mask cleanup and polygon extraction quality.
- Geospatially motivated computer-vision work on UAV mosaic data.


## Limitations and next steps

- The example uses a compact bundled mosaic rather than a large benchmark split.
- Polygon quality depends on segmentation thresholds and morphology parameters.
- Next steps: add IoU/polygon metrics and export GeoJSON examples.

