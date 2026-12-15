# simple-linreg

Linear regression in Rust with one or several inputs, trained with gradient
descent.
It has no dependencies by default.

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

## Several inputs

`fit_multi` takes one row of inputs per data point:

```rust
use simple_linreg::{Error, Trainer};

fn main() -> Result<(), Error> {
    // Mileage and age of each car.
    let cars = [[50_000.0, 3.0], [120_000.0, 8.0], [90_000.0, 5.0], [20_000.0, 6.0]];
    let prices = [7_100.0, 4_200.0, 5_700.0, 6_800.0];

    let model = Trainer::new().fit_multi(&cars, &prices)?;

    println!("{}", model.estimate(&[70_000.0, 4.0])?);
    println!("{}", model.r_squared(&cars, &prices)?);
    Ok(())
}
```

It returns a `MultiModel`, with the same scores as `Model`. With the `csv`
feature, `read_csv_multi("cars.csv", &["km", "age"], "price")` reads the rows
from a file.

If two inputs are almost proportional to each other, training needs many more
iterations, and their separate thetas mean little.

## Optional features

| Feature | What it adds | Dependency |
| --- | --- | --- |
| `csv` | Reads datasets, saves and loads trained models | `csv` |
| `plot` | Draws the data and the regression line as an SVG image | `plotters` |

```sh
cargo add simple-linreg --features csv,plot
```

```rust
use simple_linreg::{Model, Plot, Trainer, read_csv};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Columns are chosen by their name in the first line of the file.
    let (sizes, prices) = read_csv("houses.csv", "size", "price")?;

    let model = Trainer::new().fit(&sizes, &prices)?;
    model.save("theta.csv")?;

    // Later, without training again:
    let model = Model::load("theta.csv")?;
    println!("{}", model.estimate(75.0));

    let svg = Plot::new()
        .title("House prices")
        .x_label("Size (m²)")
        .y_label("Price")
        .to_svg(&sizes, &prices, Some(&model))?; // None draws only the points
    std::fs::write("plot.svg", svg)?;
    Ok(())
}
```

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
