# RCL-STPP

Reference implementation of **Renewal-Conditioned Localization
Spatio-Temporal Point Process (RCL-STPP)** for next-accident forecasting. This
public example uses New York to reproduce the paper's event-level pipeline:
predict the next inter-accident interval, condition spatial competition on the
predicted arrival state, retain multiple regional hypotheses, and refine the
next location in continuous coordinates.For paper"When Accidents Happen Shapes
Where They Occur: Proactive Traffic Safety Prediction from Irregular Event Histories"

## Components

- `models/rcl_stpp.py`: joint temporal-spatial model and dual-condition loss.
- `models/spectral_renewal.py`: gated GRU encoder and mixture-lognormal renewal
  head.
- `models/hierarchical_spatial.py`: TCMH regional competition, Top-K decoding,
  re-scoring and coordinate refinement.
- `data/preprocess_NY.py`: chronological New York preprocessing.
- `train.py` and `evaluate.py`: paper-aligned training and test entry points.
- `ComparedMethod/`: New York model artifacts for the reported baselines.

## Environment

Python 3.10 or later is recommended. Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Data

The processed New York split used in the paper is included in
`data/processed/`, so training and evaluation can be run directly. The raw
US-Accidents CSV is not included.

To regenerate the split, place `US_Accidents_March23.csv` in `data/raw/` and
run:

```bash
python data/preprocess_NY.py \
  --input_csv data/raw/US_Accidents_March23.csv \
  --output_dir data/processed
```

The preprocessing follows the paper protocol: non-overlapping seven-day
windows, at most 128 historical events per sample, chronological 7:2:1
train/test/validation construction, and normalization fitted on the training
split only. The expected paper split contains 12,785 training, 3,653 test and
1,827 validation samples.

## Training

Run the New York configuration used in the paper:

```bash
python train.py --data_dir data/processed
```

The defaults are batch size 128, 20 epochs, learning rate `1e-4`, weight decay
`1e-5`, six lognormal components, a `16 x 16` spatial grid, four retained
hypotheses and hypothesis temperature `0.7`. Checkpoints are written to
`run/checkpoints/`.

## Evaluation

```bash
python evaluate.py \
  --data_dir data/processed \
  --checkpoint result/checkpoints_NY/best_model_NY.pth
```

Evaluation reports Time NLL, Time MAE in days, Spatial ED in latitude-longitude
degrees, and normalized Spatial ED. The checkpoint stores its model
configuration, and evaluation reconstructs that configuration before loading
the state dictionary.

## Reproducibility Notes

- The default random seed is 42.
- New York is the only city exposed by this reference pipeline.
- No test samples are used to fit scalers or select model parameters.
- `result/` contains the archived checkpoints for the four reported cities.

## Citation

Please cite the accompanying manuscript, *When Accidents Happen Shapes Where
They Occur: Proactive Traffic Safety Prediction from Irregular Event
Histories*, when using this implementation.
