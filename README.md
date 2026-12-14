# Emulating the EUMETSAT MTG FCI cloud mask with a U-Net

>**Research prototype, not for operational or commercial use.**
>EUMETSAT data are not included and are not redistributed; users must obtain their own EUMETSAT licence.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24598531.svg)](https://doi.org/10.5281/zenodo.24598531)

This project trains a small convolutional network (U-Net) to reproduce the operational
**cloud mask** of EUMETSAT's new geostationary imager, **MTG-I1 FCI**, from seven of its
Level 1c channels, over the Mediterranean. It is an end-to-end prototype: data access,
preprocessing, cloud-optimised storage, training with experiment tracking, evaluation
against a simple baseline and error analysis.

![Test scene: input, reference, prediction and errors](figures/test_2026112212.png)

*Unseen test scene, 22 November 2026 at 12 UTC. Errors (bottom right) are mostly thin
lines along cloud edges and in thin, streaky clouds.*

## Key results

Six test scenes (22–24 November 2026, 00 and 12 UTC) that the model never saw during
training. Scores are for the "cloudy" class, computed over all valid pixels.

| Subset | U-Net IoU | Threshold IoU | U-Net recall | U-Net precision |
|---|---|---|---|---|
| All test scenes | **0.846** | 0.559 | 0.923 | 0.910 |
| Day (12 UTC) | 0.879 | 0.642 | 0.940 | 0.931 |
| Night (00 UTC) | 0.805 | 0.492 | 0.901 | 0.883 |
| Cloud edges (within ~4 km) | 0.623 | 0.340 | 0.770 | 0.766 |
| Cloud interiors | 0.958 | 0.648 | 0.987 | 0.969 |

The baseline labels a pixel as cloudy when its 10.5 µm brightness temperature is below a
threshold. The threshold (282 K) was tuned on the training scenes only.

- **The network adds real value over the obvious rule:** IoU 0.85 against 0.56.
- **A fixed threshold does not generalise.** It scores 0.69 on the scenes it was tuned on
  and 0.56 on the test scenes. At night it confuses cold land surfaces with cloud
  (precision 0.55).
- **The network degrades less at night** (0.88 to 0.81), when the visible channels carry
  no signal and only infrared information is left.
- **Almost all errors are at cloud edges:** IoU 0.96 inside clouds, 0.62 within about 4 km
  of a cloud boundary.

Full scores: `results/test_scores.csv`. Training log: `results/train_log.txt`.

## What the model learns, and what it does not

The target is the **operational EUMETSAT product**, which is itself the output of an
algorithm, not ground truth. An IoU of 0.85 means that the network reproduces the
operational cloud mask to that level; it does not mean that it finds 85% of the real
clouds. The purpose of the project is to show a complete, correctly validated workflow
on real MTG data, not to improve on the operational product.

## Data

| Dataset | Collection | Role |
|---|---|---|
| FCI Level 1c Normal Resolution (FDHSI) | `EO:EUM:DAT:0662` | inputs |
| FCI Level 2 Cloud Mask | `EO:EUM:DAT:0678` | labels |

- 26 scenes: 12–24 November 2026, at 00 and 12 UTC (repeat cycle starting at the full hour).
- Inputs: 7 channels, `vis_06`, `nir_16` (reflectance, %) and `ir_38`, `wv_63`, `ir_87`,
  `ir_105`, `ir_123` (brightness temperature, K). The 1 km visible channels are averaged
  to the 2 km infrared grid.
- Labels: `cloud_state` 1 → clear (0); 2 and 3 → cloudy (1); everything else (space,
  rare values) → ignored (255).
- Area: 30–46°N, 6°W–37°E, a window of 661 × 1855 pixels on the 2 km FCI grid.
- Split **by day**, to avoid near-duplicate images in training and test:

| Set | Days | Scenes |
|---|---|---|
| Training | 12–20 November | 18 |
| Validation (model selection) | 21 November | 2 |
| Test (used once, at the end) | 22–24 November | 6 |

![Day and night sample](figures/sample_20261120.png)

## Method

1. **Download** (`src/download_pairs.py`): each FCI Level 1c scene is split into 40
   horizontal chunks. Only chunks 30–37, which cover 24–55°N, are downloaded with
   `eumdac download --entry`: about 200 MB per scene instead of about 1 GB
   (`src/check_chunks.py` verifies the coverage).
2. **Preprocessing** (`src/prepare_data.py`): channels are read with `satpy`, the cloud mask
   is oriented and checked against the imagery, the Mediterranean window is cut and each
   scene is saved as a **Zarr** store with inputs, labels, latitude and longitude
   (556 MB for 26 scenes).
3. **Training** (`src/train.py`): U-Net with three levels and 1.9 million parameters.
   Random 256 × 256 tiles with random flips; per-channel normalisation from the training
   scenes only; cross-entropy loss that ignores invalid pixels; AdamW with a cosine
   learning-rate schedule; 25 epochs of 100 batches of 8 tiles. The model with the best
   validation IoU is kept (0.885). Runs are tracked with **MLflow**. Training takes about
   25 minutes on an Apple-silicon laptop GPU (MPS).
4. **Evaluation** (`src/evaluate.py`): whole-scene inference on the test days; comparison
   with the threshold baseline; scores by day and night and by cloud edges and interiors;
   error maps.

## Pitfalls found along the way

1. **Cloud mask orientation.** The `cloud_state` array is stored upside down with respect
   to the north-up images returned by `satpy` (`upper_right_corner="NE"`). This was found
   quantitatively: the correlation between the 10.5 µm brightness temperature and the
   cloud flag is −0.70 after a vertical flip, and between −0.32 and +0.14 for the other
   orientations (`python src/prepare_data.py --check`).
2. **Closed NetCDF files with lazy loading.** `satpy` reads data lazily with dask. If the
   original `Scene` goes out of scope after `resample`, its files are closed and the
   computation fails with `NetCDF: Not a valid ID`. The fix is to keep a reference to the
   original scene.
3. **The full-disk grid is not the data coverage.** With only some chunks loaded, `satpy`
   still returns the full-disk area; the coverage must be checked on valid data values.
4. **Visible channels at night** are zero, with detector noise that shows as vertical
   stripes. They are kept: after normalisation they act as a day/night indicator.
5. **The 3.8 µm channel is about 15 K warmer by day** than at night, because it also
   receives reflected sunlight. This is expected physics, but it matters when a model
   is trained on mixed day and night scenes.

## Limitations

- 26 scenes from one month, two times of day and one region. Results are indicative.
- Validation uses a single day; model selection could be noisier than the scores suggest.
- Scores measure agreement with the operational product, not with independent
  observations (for example lidar or surface reports).
- Pixels flagged as space or with rare `cloud_state` values are excluded from training
  and scoring.

## Next steps

With more time, the most useful extensions would be:

- **Solar zenith angle as an extra input**, so that the network knows exactly when the
  visible channels are informative, instead of inferring it from near-zero reflectances.
- **More days, seasons and times of day**, including dawn and dusk, where cloud masking
  is hardest, and cross-validation by blocks of days.
- **Three classes** (clear, partly cloudy, cloudy) instead of two, and calibrated
  probabilities instead of a binary mask.
- **Comparison with independent observations**, to measure skill against the real sky
  rather than against the operational product.
- **Running the pipeline next to the data**, on the European Weather Cloud, with the
  EUMETSAT Data Tailor for server-side subsetting.

## How to reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
eumdac auth --interactive            # EUMETSAT account with MTG data licence
python src/download_pairs.py         # about 5 GB of Level 1c chunks
python src/prepare_data.py --check   # orientation test, then set VARIANT in the script
python src/prepare_data.py
python src/inspect_data.py
python src/train.py                  # add --epochs 1 --steps 20 for a quick test
python src/evaluate.py
mlflow ui                            # optional: browse the training runs
```

The trained weights are in `results/unet_best.pt` and the normalisation statistics in
`results/norm.json`, so `src/evaluate.py` can be run without retraining once the data
are prepared.

## Repository structure

```
src/download_pairs.py   download of FCI Level 1c chunks and cloud masks
src/check_chunks.py     latitude coverage of the downloaded chunks
src/prepare_data.py     orientation check, Mediterranean window, Zarr stores
src/inspect_data.py     day/night sample figure and channel statistics
src/train.py            U-Net, data sampling, training with MLflow
src/evaluate.py         test scores, threshold baseline, error maps
results/                weights, normalisation, scores, training log
figures/                figures used in this README
```

## Attribution

Contains modified EUMETSAT MTG FCI data (2026).

## Author

Roberto Spina — Technologist at INAF (Catania Astrophysical Observatory); geologist and
computer scientist (PhD in Computer Science).
ORCID: [0000-0001-7393-7249](https://orcid.org/0000-0001-7393-7249)
· [LinkedIn](https://linkedin.com/in/robspina)

This is a personal project, developed independently with publicly available data;
it is not an official INAF product. Code released under the MIT License.

## Data and licence

The code is released under the MIT License.

EUMETSAT FCI data (Level 1c Normal Resolution, EO:EUM:DAT:0662; Level 2 Cloud Mask, EO:EUM:DAT:0678) are not included and are not redistributed. Users must obtain their own EUMETSAT licence and download the data with `eumdac`.

The trained model weights (`results/unet_best.pt`) are derived from EUMETSAT data and are released for non-commercial research use only.

Contains modified EUMETSAT MTG FCI data (2026).
