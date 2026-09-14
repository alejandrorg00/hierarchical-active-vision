# Dataset simulation

This workflow uses the same online simulator as the check notebooks. It runs
bottom-up active vision over object/orientation grids and writes AP-CLTT-ready
sequences:

```text
sweep_00000/
├── metadata_*.csv
└── obj_00000/
    └── rot_el+30.0_az+315.0/
        ├── RGB/
        ├── EVENTS/
        ├── LUM/
        ├── saccades.dat
        ├── events.dat
        └── frame_metadata.csv
```

`saccades.dat` stores both absolute targets and relative actions:

```text
t_us target_x_px target_y_px dx_px dy_px
```

The AP-CLTT loader reads `dx_px, dy_px` and applies its training convention
`[dx_px, -dy_px]` explicitly.

Example:

```bash
python dataset_simulation/generate_dataset.py \
  --objects-dir /data/objects \
  --output-root /scratch/hav_dataset \
  --start 0 --end 100 --seed 0 --gpu 0
```
