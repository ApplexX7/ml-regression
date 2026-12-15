# Changelog

## 1.2.1

First version on crates.io.

- The package is now called `ml-regression` (before: `simple-linreg`)
- `csv` feature: `csv_columns` lists the column names of a file

## 1.2.0

Linear regression with several inputs. Code written for 1.1.0 works unchanged.

- `Trainer::fit_multi` and `MultiModel`: training, estimates, mean squared
  error and R² score
- `Error`: new variants `InputCountMismatch`, `NoInputs` and `ConstantInput`
- `csv` feature: `read_csv_multi`, `MultiModel::save` and `MultiModel::load`

## 1.1.0

First release.

- `Trainer`: gradient descent with a configurable learning rate and number of
  iterations
- `Model`: estimates, mean squared error and R² score
- `Error`: typed errors for invalid data, invalid settings and divergence
- `csv` feature: `read_csv`, `Model::save` and `Model::load`
- `plot` feature: `Plot` draws the data and the regression line as SVG
