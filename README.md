# simple-linreg

Simple linear regression (one feature) in Rust, trained with gradient descent.
It has no dependencies.

## Install

```sh
cargo add simple-linreg
```

## Usage

```rust
use simple_linreg::{Error, Trainer};

fn main() -> Result<(), Error> {
    let x = [1.0, 2.0, 3.0, 4.0];
    let y = [3.0, 5.0, 7.0, 9.0]; // y = 1 + 2x

    let model = Trainer::new().fit(&x, &y)?;

    assert!((model.estimate(10.0) - 21.0).abs() < 1e-6);
    assert!(model.r_squared(&x, &y)? > 0.999);
    Ok(())
}
```

The settings can be changed. These are the defaults:

```rust
let trainer = Trainer::new().learning_rate(0.1).iterations(10_000);
```

| Method | Result |
| --- | --- |
| `Trainer::fit(&x, &y)` | Trains and returns a `Model` |
| `Model::estimate(x)` | `theta0 + (theta1 * x)` |
| `Model::mean_squared_error(&x, &y)` | Average squared error, 0 is a perfect fit |
| `Model::r_squared(&x, &y)` | R² score, 1 is a perfect fit |

## ft_linear_regression

This library started as the 42 project `ft_linear_regression`: predicting the
price of a car from its mileage. The programs are in the
[repository](https://github.com/ApplexX7/ft_linear_regression), not in the
published crate. Run them from the root of the repository:

```sh
cargo run --bin train       # trains on data.csv and saves theta.csv
cargo run --bin predict     # asks for a mileage and estimates the price
cargo run --bin plot        # draws the cars and the regression line in plot.svg
cargo run --bin precision   # prints the R² score and the typical error
```

Before training, both thetas are 0, so every estimate is 0.

## License

[MIT](LICENSE)
