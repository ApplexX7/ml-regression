# ML Regression app

A window to learn from your own data and make predictions, without writing
code. It is built with [`ml-regression`](../README.md).

![The app, with the data, the regression line and a prediction](screenshot.png)

## Start it

You need Rust 1.95 or newer. From the root of the repository:

```sh
cargo run -p ml-regression-app
```

The first build takes a while, because the window library is large. The app has
been tested on Ubuntu, in WSL. On a Linux desktop that uses X11, it also needs
the package `libxkbcommon-x11-0`.

The buttons at the top right work on every screen: Help explains each step, and
the other one changes between light and dark mode.

## Use it

### 1. Choose your data

![The start screen](start.png)

First, say what you predict from:

- **One input**: for example, the price of a car from its km.
- **Several inputs**: for example, the price of a car from its km, its age and
  its power.

Then choose a file on the left, or paste your data on the right and press Use this
data. Both work the same way.

- **Files**: click a folder to open it, or a file to use it. In WSL, the Windows
  files button opens the files of Windows.
- **Pasted data**: type it, or copy it from another program, such as cells from
  a spreadsheet.

The data needs at least 2 rows, and 2 columns of numbers. For several inputs, it
needs at least 3 columns:

```csv
size,price
30,100
50,160
80,250
```

- The first line can contain the names of the columns, or data.
- Values can be separated by commas, semicolons, tabs or spaces.
- Write decimals with a point, such as `1234.5`.
- Columns with other text are hidden, and the bar at the bottom says why.

### 2. Choose the columns

![The screen to choose and name the columns](columns.png)

- **One input**: X is the number you know, and Y is the number to predict.
- **Several inputs**: check all the numbers you know. Y is the number to
  predict.

You can change the names, and also change your mind about the number of inputs.
Check the table to see that your data was read correctly, then press Continue.

### 3. Train

Press Train to learn from the data.

- **Learning rate**: the size of each training step. If training fails, try a
  smaller one.
- **Iterations**: the number of steps. More steps take longer.

Training runs in the background, so the window stays usable. Reset forgets the
result.

### 4. Check the result

| Value | Meaning |
| --- | --- |
| theta0 | The estimate when X is 0 |
| theta1 | How much the estimate changes when the input grows by 1 |
| R² score | How well the line fits: 1 is perfect, 0 is no better than the average |
| Loss | How far the estimates are from the data: 0 is perfect, and lower is better |

#### Choose the loss

![The menu with the five losses](loss.png)

There are several ways to measure the errors. Choose one in the menu: the value
changes at once, without training again.

| Loss | What it shows | Use it when |
| --- | --- | --- |
| RMSE | A typical error, in the unit of Y | You are not sure. Large errors count more |
| MAE | The average error, in the unit of Y | A few extreme values should not count too much |
| MSE | The average squared error | You want the number that training lowers |
| L1 | All the errors added together | You need the total error |
| L2 | All the squared errors added together | You need the total squared error |

L1 and L2 grow with the number of rows, so do not use them to compare datasets
of different sizes. The loss only measures the result: it does not change the
line or the predictions.

### 5. Predict

Type what you know. The estimated Y appears while you type, and as a diamond on
the graph if there is one input. Estimates far away from your data are less
reliable.

### With several inputs

![The app with three inputs](several-inputs.png)

There is one theta for each input: how much the estimate changes when this input
grows by 1 and the others stay the same. To predict, fill in all the fields.

Several inputs cannot be drawn as one line, so the graph compares the estimate
of each row with its real value. The closer the points are to the line, the
better.

If two inputs say almost the same thing, such as km and miles, the estimates are
still good, but their separate thetas mean little.

### Use other data

New data goes back to the first screen, and Columns to the second one. Changing
only the names keeps the trained model.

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

A saved model can only be loaded with the same number of inputs. The car price
programs can use models with one input.

## The code

| File | Content |
| --- | --- |
| [`src/main.rs`](src/main.rs) | Opens the window |
| [`src/state.rs`](src/state.rs) | The data, the model and the actions, with their tests |
| [`src/table.rs`](src/table.rs) | Turns text into columns of numbers |
| [`src/folder.rs`](src/folder.rs) | Lists the data files of a folder |
| [`src/start.rs`](src/start.rs) | The screen to choose the data |
| [`src/columns.rs`](src/columns.rs) | The screen to choose X and Y |
| [`src/theme.rs`](src/theme.rs) | The colors, the cards and the main buttons |
| [`src/ui.rs`](src/ui.rs) | The screen to train and predict, the top bar and the help |
