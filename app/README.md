# ML Regression app

A window to learn from your own data and make predictions, without writing
code. It is built with [`ml-regression`](../README.md).

![The app, with the data, the regression line and a prediction](screenshot.png)

## Install it

There are installers for Windows, macOS and Linux, and commands for the terminal.
The [main README](../README.md#install-the-app) has the steps for each system.

Afterwards, open **ML Regression** from your list of apps. A click or a key skips
the opening animation.

## Use it

### 1. Choose a model

![The home screen with the two models](home.png)

- **Linear regression** predicts from one value: for example, the price of a car
  from its km.
- **Multiple linear regression** predicts from several values: for example, the
  price of a car from its km, its age and its power.

The Home button brings you back here at any time.

### 2. Choose your data

![The screen to choose a file or paste data](start.png)

Choose a file on the left, or paste your data on the right and press Use this
data. Both work the same way.

- **Recent files**: click one of the last five files to use it again. See
  [what the app remembers](#what-the-app-remembers).
- **Files**: press Browse to choose a file with the window of your system, or use
  the list: click a folder to open it, or a file to use it. In WSL, as in the
  picture, there is no Browse button, but the Windows files button opens the
  files of Windows.
- **Pasted data**: type it, or copy it from another program, such as cells from
  a spreadsheet.

The data needs at least 2 rows, and 2 columns of numbers. For multiple
linear regression, it needs at least 3 columns:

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

### 3. Choose the columns

![The screen to choose and name the columns](columns.png)

- **Linear regression**: X is the number you know, and Y is the number to
  predict.
- **Multiple linear regression**: check all the numbers you know. Y is the number
  to predict.

You can change the names, and also change your mind about the model.
Check the table to see that your data was read correctly, then press Continue.

### 4. Train

Press Train to learn from the data.

- **Learning rate**: the size of each training step. If training fails, try a
  smaller one.
- **Iterations**: the number of steps. More steps take longer.

Training runs in the background, so the window stays usable. Reset forgets the
result.

### 5. Check the result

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

### 6. Predict

Type what you know. The estimated Y appears while you type, and as a diamond on
the graph with linear regression. Estimates far away from your data are less
reliable.

### With multiple linear regression

![The app with three inputs](several-inputs.png)

There is one theta for each input: how much the estimate changes when this input
grows by 1 and the others stay the same. To predict, fill in all the fields.

Several inputs cannot be drawn as one line, so the graph compares the estimate
of each row with its real value. The closer the points are to the line, the
better.

If two inputs say almost the same thing, such as km and miles, the estimates are
still good, but their separate thetas mean little.

### Use other data

New data goes back to the screen to choose the data, and Columns to the screen to
choose the columns. Changing only the names keeps the trained model.

### The graph

- Drag to move it
- Hold Ctrl and scroll to zoom
- Double-click to see everything again

### Save your work

The app asks where to save each file. In WSL, it saves in the folder of the file
list instead, and replaces the file if it already exists.

| Button | What it saves | Suggested name |
| --- | --- | --- |
| Save model | The trained model, to use it again with Load model | `theta.csv` |
| Export graph as SVG | The graph, as an image that stays sharp at any size | `plot.svg` |
| Screenshot | A picture of the whole window | `ml-regression.png` |

A saved model can only be loaded with the same number of inputs. The car price
programs can use models with one input.

### Change the theme

The Theme button offers light, dark, or the same as the computer.

### What the app remembers

The app remembers the theme, the last model, the last folder and where the last
five files are. It does not copy your files, except for data you paste: it keeps
the last one, so that you can use it again.

- Uncheck Remember, next to Recent files, to stop remembering files.
- Press Forget all to empty the list and delete the pasted data.

Everything is in one folder on your computer. Delete it to start again:

| System | Folder |
| --- | --- |
| Windows | `%APPDATA%\ml-regression` |
| macOS | `~/Library/Application Support/ml-regression` |
| Linux | `~/.config/ml-regression` |

## For developers

You need Rust 1.95 or newer. From the root of the repository:

```sh
cargo run -p ml-regression-app
```

The first build takes a while, because the window library is large. On a Linux
desktop that uses X11, the app also needs the package `libxkbcommon-x11-0`. The
installers already take care of it.

GitHub builds the installers with
[cargo-packager](https://github.com/crabnebula-dev/cargo-packager), and tests them
on each system. The steps are in
[`installers.yml`](../.github/workflows/installers.yml).

### The code

| File | Content |
| --- | --- |
| [`src/main.rs`](src/main.rs) | Opens the window |
| [`src/state.rs`](src/state.rs) | The data, the model and the actions, with their tests |
| [`src/kind.rs`](src/kind.rs) | The list of models. A new one starts here |
| [`src/table.rs`](src/table.rs) | Turns text into columns of numbers |
| [`src/folder.rs`](src/folder.rs) | Lists the data files of a folder |
| [`src/settings.rs`](src/settings.rs) | What the app remembers |
| [`src/dialogs.rs`](src/dialogs.rs) | The windows of the system to open and save files |
| [`src/screenshot.rs`](src/screenshot.rs) | Saves a picture of the window |
| [`src/splash.rs`](src/splash.rs) | The opening animation |
| [`src/icon.rs`](src/icon.rs) | Draws the icon |
| [`src/home.rs`](src/home.rs) | The home screen |
| [`src/start.rs`](src/start.rs) | The screen to choose the data |
| [`src/columns.rs`](src/columns.rs) | The screen to choose X and Y |
| [`src/theme.rs`](src/theme.rs) | The colors, the cards and the main buttons |
| [`src/ui.rs`](src/ui.rs) | The screen to train and predict, the top bar and the help |
| [`icons`](icons) | The icon, in the formats of each system |
| [`homebrew`](homebrew) | The file that installs the app with Homebrew |
