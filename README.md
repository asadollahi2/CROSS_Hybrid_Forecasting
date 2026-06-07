# CROSS Hybrid Forecasting Framework

This repository contains the final implementation and supplementary materials for the manuscript:

**Rule-Based Hybrid Neural Architecture for Reproducible Macroeconomic Forecasting**

The code implements the final leakage-safe `STRUCTAUX_v1` configuration used for the primary Iraq macroeconomic forecasting experiment.

## Repository structure

```text
CROSS_Hybrid_Forecasting/
├── README.md
├── requirements.txt
├── code/
│   └── hyb3_final_STRUCTAUX_v1.py
├── data/
│   ├── filled_data_final_validated.xlsx
│   ├── simple_residuals.xlsx
│   └── data_description.md
├── results/
│   ├── preds2023_cross_v3_final_STRUCTAUX_v1.xlsx
│   ├── preds2023_cross_v3_final_STRUCTAUX_v1.csv
│   └── figures/
└── supplementary/
    └── attention_visualization.png
```

## Data

The main script expects the following files in the repository root or in the working directory:

- `filled_data_final_validated.xlsx`
- `simple_residuals.xlsx`

`filled_data_final_validated.xlsx` is the final validated and imputed annual macroeconomic dataset used in the manuscript.  
`simple_residuals.xlsx` contains the residual-correction inputs used by the Simple branch for the primary Iraq experiment.

The raw indicators were obtained from publicly available World Bank series and then processed using the leakage-safe imputation and validation procedure described in the manuscript.

## How to run

1. Create a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place the data files in the working directory:

```text
filled_data_final_validated.xlsx
simple_residuals.xlsx
```

4. Run:

```bash
python code/hyb3_final_STRUCTAUX_v1.py
```

## Expected outputs

The script creates:

```text
preds2023_cross_v3_final_STRUCTAUX_v1.xlsx
preds2023_cross_v3_final_STRUCTAUX_v1.csv
```

The Excel file contains branch-level forecasts, CROSS routing diagnostics, and run metadata.

## Reproducibility notes

- Random seed is fixed at `42`.
- Scaling is fitted on training data only.
- Lagged features are constructed before chronological splitting and used under train-only temporal evaluation.
- Routing diagnostics use pre-forecast historical evidence; target-year errors are reported only after forecast generation.
- Some stochastic variation may remain due to GPU/backend-level nondeterminism.

## Citation

If using this code, please cite the accompanying manuscript.
# CROSS_Hybrid_Forecasting
