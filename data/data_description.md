# Data description

## Main files required by the code

### `filled_data_final_validated.xlsx`
Final cleaned, validated, and imputed annual macroeconomic dataset used for the primary Iraq experiment.

Required columns:

- Year
- Employment Rate
- Inflation
- Exchange Rate
- Gross Fixed Capital Formation
- GDP
- Trade Balance
- Exports
- Current Account Balance
- Savings
- Unemployment
- Internet Usage
- Brent Crude Price
- FDI
- Imports

### `simple_residuals.xlsx`
Residual-correction file used by the Simple branch for the Iraq experiment.

Expected columns:

- Year
- Employment Rate
- Inflation
- Exchange Rate
- Gross Fixed Capital Formation

## Raw data

The raw macroeconomic indicators were obtained from publicly available World Bank series.  
The repository includes the final validated dataset used to reproduce the manuscript results.  
If raw files are included, place them in `data/raw/` and document their download dates and indicator codes.
