# Data (not included)

Place the hackathon parquet files here:

```
data/
├── madrid_train.parquet     # Madrid: training city (labelled)
├── amsterdam_data.parquet   # Amsterdam: transfer city (labelled)
└── amsterdam_test.parquet   # optional: Amsterdam held-out test pixels
```

The files come from the DSRH 2026 Building Age Classification hackathon organisers. They are too large for GitHub (100 MB file limit) and are not ours to redistribute.

Each row is one Landsat observation of one 30 m pixel: `px_key`/`py_key` (grid position), `year`, up to three observations per year of six bands (Blue, Green, Red, NIR, SWIR1, SWIR2) with `qa_valid` flags, and the label `weighted_mean_year`.
