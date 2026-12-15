# Changelog

## 0.1.0

First release.

- `Trainer`: gradient descent with a configurable learning rate and number of
  iterations
- `Model`: estimates, mean squared error and R² score
- `Error`: typed errors for invalid data, invalid settings and divergence
- `csv` feature: `read_csv`, `Model::save` and `Model::load`
- `plot` feature: `Plot` draws the data and the regression line as SVG
