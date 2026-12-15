# ML Regression app

A window to try linear regression on your own data, without writing code. It is
built with [`ml-regression`](../README.md).

![The app, with the data, the regression line and a prediction](screenshot.png)

## Start it

You need Rust 1.95 or newer. From the root of the repository:

```sh
cargo run -p ml-regression-app
```

The first build takes a while, because the window library is large. The app has
been tested on Ubuntu, in WSL.

A help window opens at the start. The Help button shows it again.

## Use it

### 1. Open your data

Type the path of a CSV file and press Open. The first line of the file must
contain the names of the columns:

```csv
size,price
30,100
50,160
80,250
```

Then choose the columns: X is the number you know, Y is the number to predict.
Columns that do not contain only numbers are not offered, and the bar at the
bottom names them.

If there is a `data.csv` in the folder where you start the app, it is opened
automatically.

### 2. Train

Press Train to find the line that is closest to the data.

- **Learning rate**: the size of each training step. If training fails, try a
  smaller one.
- **Iterations**: the number of steps. More steps take longer.

Training runs in the background, so the window stays usable. Reset forgets the
result.

### 3. Check the result

| Value | Meaning |
| --- | --- |
| theta0 | The estimate when X is 0 |
| theta1 | How much the estimate changes when X grows by 1 |
| R² score | How well the line fits: 1 is perfect, 0 is no better than the average |
| Typical error | How far the estimates usually are from the data, in the unit of Y |

### 4. Predict

Type a value of X. The estimated Y appears while you type, and as a diamond on
the graph. Estimates far away from your data are less reliable.

### The graph

- Drag to move it
- Hold Ctrl and scroll to zoom
- Double-click to see everything again

### Files

These buttons use the folder where you started the app, and replace the file if
it already exists.

| Button | File |
| --- | --- |
| Save model | `theta.csv` |
| Load model | `theta.csv` |
| Export graph as SVG | `plot.svg` |

## Limits

The app works with one input. For several inputs, use
[`Trainer::fit_multi`](../README.md#several-inputs) from the library.

## The code

| File | Content |
| --- | --- |
| [`src/main.rs`](src/main.rs) | Opens the window |
| [`src/state.rs`](src/state.rs) | The data, the model and the actions, with their tests |
| [`src/ui.rs`](src/ui.rs) | What is on the screen |
