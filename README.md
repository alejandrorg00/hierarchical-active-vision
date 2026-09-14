# Hierarchical Active Vision

Bio-inspired active vision with bottom-up proto-object attention, DVS foveation,
action-conditioned latent prediction, and top-down oculomotor control.

The online loop is:

```text
3D object
→ fixational RGB sequence
→ DVS events
→ bottom-up candidate generation
→ AP-CLTT candidate prediction
→ top-down candidate selection
→ physical camera saccade
```

## Main notebooks

### `nb_check_online.ipynb`

Checks the bottom-up closed loop:

```text
fixation events
→ proto-object saliency
→ bottom-up sampling
→ camera saccade
→ next fixation
```

### `nb_check_td.ipynb`

Runs a paired three-policy comparison from the same object, scene, seed, and
initial retinal fixation:

1. **Bottom-up**: the second-stage selection is uniform among bottom-up
   candidates (`alpha=0`).
2. **TD latent change**: selects candidates predicted to change the current
   AP-CLTT latent representation.
3. **TD cumulative predictive entropy**: selects candidates predicted to reduce
   class entropy after combining their predicted latent with all actually
   observed foveation latents.

The notebook also plots all three trajectories with the same cumulative
128-dimensional probe used by the entropy controller.

## Bundled AP-CLTT checkpoint

The repository contains a model-only conversion of:

```text
logs/rf_predact_seed0/models/epoch_99.pt
```

at:

```text
models/apcltt/rf_predact_seed0/epoch_99_model.pt
```

The optimizer state was removed. The checkpoint contains:

```text
ResNet-18 backbone             3 × 128 × 128 → 512
SimCLR projection             512 → 128
Action encoder                  2 → 128
Transition predictor          640 → 128
Target projection             512 → 128
Online classifier             512 → 70
```

This legacy checkpoint expects action inputs:

```text
[target_x_px, -target_y_px]
```

Newly trained models using the corrected dataset schema should use:

```text
[dx_px, -dy_px]
```

## Top-down utilities

### Latent change

For candidate action `k`:

```text
utility(k) = 1 - cosine(z_current, z_predicted_next(k))
```

This is label-free and measures predicted representational novelty relative to
the current foveation.

### Cumulative predictive entropy

Let the real observed target latents be `z_1, ..., z_t`. For every candidate:

```text
candidate_mean(k) = (sum_i z_i + z_predicted_next(k)) / (t + 1)
```

An offline-trained linear probe maps the candidate cumulative mean to class
logits. The utility is:

```text
utility(k) = current_cumulative_entropy - predicted_candidate_entropy(k)
```

The probe is task-aware but AP-CLTT remains frozen.

## Train the cumulative probe

The dataset is not bundled. It must contain generated sequence folders with
`metadata.csv` or `metadata_*.csv`, `EVENTS/fov_events`, and `saccades.dat`.

Run:

```bash
python training/train_cumulative_probe.py \
  --data-root /path/to/generated/dataset \
  --n-values 1 2 3 4 5 10 \
  --epochs 250
```

The default output is:

```text
models/apcltt/rf_predact_seed0/cumulative_predictive_probe.pt
```

The training procedure:

1. freezes AP-CLTT;
2. extracts real 128-D `target_projection` latents;
3. forms cumulative means for several numbers of foveations;
4. optionally adds examples in which the last real latent is replaced by the
   AP-CLTT-predicted latent;
5. trains one shared standardized `128 → n_classes` linear probe;
6. stores probe weights, feature statistics, class mapping, and metrics.

`nb_check_td.ipynb` can train this probe automatically when it is missing. Set:

```python
PROBE_DATA_ROOT = Path(r"/path/to/generated/dataset")
```

or define:

```bash
HAV_PROBE_DATA_ROOT=/path/to/generated/dataset
```

## Dataset simulation

Generate bottom-up sensorimotor sequences with:

```bash
python dataset_simulation/generate_dataset.py \
  --objects-dir /data/blend_objects \
  --output-root /scratch/hav_dataset \
  --start 0 \
  --end 100 \
  --seed 0 \
  --gpu 0 \
  --clean-output
```

Typical output:

```text
sweep_00000/
├── metadata_00000_00100_seed0.csv
└── obj_00000/
    └── rot_el+30.0_az+315.0/
        ├── RGB/
        ├── EVENTS/
        │   ├── crops/
        │   └── fov_events/
        ├── LUM/
        ├── saccades.dat
        ├── events.dat
        └── frame_metadata.csv
```

Merge metadata shards with:

```bash
python dataset_simulation/merge_metadata.py /scratch/hav_dataset/sweep_00000
```

## Sensorimotor action schema

Every new `saccades.dat` uses:

```text
t_us target_x_px target_y_px dx_px dy_px
```

- positive image `x`: right;
- positive image `y`: down;
- model input flips the vertical sign;
- explicit absolute and relative fields preserve legacy compatibility.

## Repository structure

```text
hierarchical-active-vision/
├── nb_check_online.ipynb
├── nb_check_td.ipynb
├── dataset_simulation/
├── training/
│   ├── probe_training.py
│   └── train_cumulative_probe.py
├── models/
│   └── apcltt/rf_predact_seed0/
│       ├── epoch_99_model.pt
│       └── metadata.json
├── src/
│   ├── scene/
│   ├── IEBCS/
│   └── attention/
└── tests/
```

## Environments

Simulation requires Blender's `bpy` module plus the packages in
`envs/simulation.yml`. Probe training does not require Blender and can use
`envs/training.yml`.

Because the AP-CLTT checkpoint exceeds GitHub's regular file-size limit, `.pt`
files are configured for Git LFS.
