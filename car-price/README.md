# Example: car price

A complete example of how to use [`ml-regression`](../README.md): it learns how
the price of a car depends on its mileage, then estimates the price of any car.

![The cars as points, with the regression line](graph.svg)

## Run it

![A terminal that trains the model, then estimates the price of a car with 70,000 km](terminal.svg)

The dataset is not in the repository, so create one first. These are made-up
cars, to try the programs. Run everything from the root of the repository:

```sh
cat > data.csv << 'EOF'
km,price
15000,9100
32000,8300
48000,8200
61000,7400
79000,7300
95000,6500
118000,6300
140000,5400
EOF
```

Then:

```sh
cargo run --bin train
cargo run --bin predict
cargo run --bin plot
cargo run --bin precision
```

Run `train` first. The other programs use the result it saves.

## The data

`data.csv` has one car per line: its mileage in km, and its price. The first
line must be `km,price`. You can use your own cars, with at least 2 different
mileages.

`train`, `plot` and `precision` also accept another file with the same two
columns:

```sh
cargo run --bin train -- other.csv
```

## The programs

The results and the graph on this page come from a dataset of 24 cars, so yours
will be different.

### `train`

Reads the data, trains the model and saves it in `theta.csv`.

```text
Trained on 24 cars from data.csv
theta0 = 8499.59964993321
theta1 = -0.021448963591702286
Saved to theta.csv
```

- `theta0` is the estimated price of a car with 0 km.
- `theta1` is how much the price changes for each km. It is negative: the more a
  car has been driven, the cheaper it is.

### `predict`

Asks for a mileage and estimates the price.

```text
Enter a mileage (km): 50000
Estimated price: 7427.15
```

Before training, both thetas are 0, so every estimate is 0.

### `plot`

Draws the cars and the regression line in `plot.svg`, which opens in any
browser. Before training, it draws only the cars.

### `precision`

Measures how well the line fits the cars.

```text
Precision on 24 cars from data.csv
R² score:      0.7330 (1 is a perfect fit)
RMSE:          667.57 (typical error, in the unit of the price)
```

RMSE is the root mean squared error: the estimates are usually wrong by about
668. It is calculated with one line of the library:

```rust
let rmse = model.loss(Loss::Rmse, &mileages, &prices)?;
```

The library has [other losses](../README.md#measure-a-linear-model) too, such as the
mean absolute error.

The R² score means that mileage explains about 73% of the differences in price.
The rest comes from things that are not in the data, such as age or brand. The
score and the RMSE are measured on the cars used for training, so they do not say
how good the estimates are for new cars.

## How it works

The model is a straight line:

```text
price = theta0 + (theta1 * mileage)
```

Training starts with both thetas at 0 and repeats the same step, up to
10,000 times:

1. Estimate the price of every car with the current thetas.
2. Compute the error of each estimate: `estimate - price`.
3. Move both thetas a little in the direction that reduces the errors:

```text
theta0 -= learning_rate * average(error)
theta1 -= learning_rate * average(error * mileage)
```

Both averages are computed before any theta changes, so the thetas are updated
at the same time. This is called gradient descent. It stops earlier if a step does not
change the thetas anymore.

To be fast, the library does not read every car again in each step: it calculates the
averages from a small summary of the data, which gives the same result.

Mileages are large numbers, which makes gradient descent unstable. The library
therefore rescales them during training (mean 0, standard deviation 1), and
converts the thetas back to km at the end.

## How it uses the library

| Program | Functions from `ml-regression` |
| --- | --- |
| `train` | `read_csv`, `Trainer::fit`, `Model::save` |
| `predict` | `Model::load`, `Model::estimate` |
| `plot` | `read_csv`, `Model::load`, `Plot::to_svg` |
| `precision` | `read_csv`, `Model::load`, `Model::r_squared`, `Model::loss` |

The main part of `train` is only this:

```rust
let (mileages, prices) = read_csv("data.csv", "km", "price")?;
let model = Trainer::new().fit(&mileages, &prices)?;
model.save("theta.csv")?;
```

## The files

| File | Content |
| --- | --- |
| [`src/lib.rs`](src/lib.rs) | Code shared by the programs: reading the data and the saved model |
| [`src/bin/train.rs`](src/bin/train.rs) | The `train` program |
| [`src/bin/predict.rs`](src/bin/predict.rs) | The `predict` program |
| [`src/bin/plot.rs`](src/bin/plot.rs) | The `plot` program |
| [`src/bin/precision.rs`](src/bin/precision.rs) | The `precision` program |
