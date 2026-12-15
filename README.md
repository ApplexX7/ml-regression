# ml-regression

Linear regression in Rust with one or several inputs, trained with gradient
descent.
It has no dependencies by default.

New here? Start with the [car price example](car-price/README.md), or try the
[app](#app) without writing code.

## What's new in 1.4.1

The app has a new yellow design, in dark and light mode. The main button of each
screen is yellow, so it is easy to see what to press next.

Since 1.4.0, the app is made for people who do not write code:

- One input or several: predict a price from the km only, or from the km, the age
  and the power together
- A graph that compares the estimates with the real values, for several inputs
- A start screen to choose a file from a list, or to paste data, such as cells
  from a spreadsheet
- A screen to choose and name the columns, with a preview of the data
- More formats: commas, semicolons, tabs or spaces, with or without names
- Light and dark mode

The library itself works exactly as in 1.3.0.

All versions are described in the
[releases](https://github.com/ApplexX7/ml-regression/releases).

## What you can use it for

Any data where you want to predict a number from other numbers:

| Field | Inputs | Prediction |
| --- | --- | --- |
| Marketing | Ad budgets | Sales |
| Real estate | Size, number of rooms | Price |
| Education | Hours studied | Exam score |
| Energy | Outside temperature | Electricity used |

It has the limits of linear regression:

- It predicts numbers, not categories such as yes or no.
- Inputs must be numbers. Text has to be converted first, for example to 0 or 1.
- It learns straight-line effects only. A low R² score can mean that the real
  effect is a curve.

## Install

```sh
cargo add ml-regression
```

## Usage

```rust
use ml_regression::{Error, Trainer};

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

Every function, setting and error is described in the
[API documentation](https://docs.rs/ml-regression).

## Several inputs

`fit_multi` takes one row of inputs per data point:

```rust
use ml_regression::{Error, Trainer};

fn main() -> Result<(), Error> {
    // Money spent on TV and online ads in each campaign.
    let budgets = [[100.0, 50.0], [200.0, 30.0], [150.0, 80.0], [50.0, 120.0]];
    let sales = [1550.0, 1750.0, 1850.0, 1750.0];

    let model = Trainer::new().fit_multi(&budgets, &sales)?;

    // Expected sales of a new campaign.
    println!("{}", model.estimate(&[120.0, 60.0])?);
    // Extra sales for each 1 spent on TV ads, then on online ads.
    println!("{:?}", model.thetas);
    println!("{}", model.r_squared(&budgets, &sales)?);
    Ok(())
}
```

It returns a `MultiModel`, with the same scores as `Model`. With the `csv`
feature, `read_csv_multi("campaigns.csv", &["tv", "online"], "sales")` reads
the rows from a file.

If two inputs are almost proportional to each other, training needs many more
iterations, and their separate thetas mean little.

## Optional features

| Feature | What it adds | Dependency |
| --- | --- | --- |
| `csv` | Reads datasets, saves and loads trained models | `csv` |
| `plot` | Draws the data and the regression line as an SVG image | `plotters` |

```sh
cargo add ml-regression --features csv,plot
```

```rust
use ml_regression::{Model, Plot, Trainer, read_csv};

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

## App

The [`app`](app/README.md) folder contains a window to try linear regression on
your own data. It is in the repository, not in the published crate.

![The app, with the data, the regression line and a prediction](app/screenshot.png)

To start it, clone the [repository](https://github.com/ApplexX7/ml-regression)
and run:

```sh
cargo run -p ml-regression-app
```

## Example

The [`car-price`](car-price/README.md) folder is a complete example: four small
programs that estimate the price of a car from its mileage. Its README explains
how to run them, how the training works and which functions of the library they
use.

![The cars as points, with the regression line](car-price/graph.svg)

To try it, clone the [repository](https://github.com/ApplexX7/ml-regression)
and follow the steps in [its README](car-price/README.md#run-it). They include a
small dataset to copy.

## Contributing

Bug reports, ideas and code are welcome. Read the
[contributing guide](https://github.com/ApplexX7/ml-regression/blob/main/CONTRIBUTING.md) first: it explains how to
start and which checks to run.

## Security

To report a security problem, do not open a public issue. Follow the
[security policy](https://github.com/ApplexX7/ml-regression/blob/main/SECURITY.md), which also explains what the
project does with your data.

## License

[MIT](LICENSE)

## To do

What we plan to add next:

- [ ] Logistic regression, to predict yes or no, such as "will this customer
  buy?"
- [ ] Edit the data in a table, inside the app
