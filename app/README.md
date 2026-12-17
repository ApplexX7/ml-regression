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

![The home screen with the three models](home.png)

- **Linear regression** predicts from one value: for example, the price of a car
  from its km.
- **Multiple linear regression** predicts from several values: for example, the
  price of a car from its km, its age and its power.
- **Logistic regression** answers yes or no, with a probability: for example,
  whether a customer will buy, from one or several values.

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

No data yet? Press Try this example to see how the model works.

The data needs at least 2 rows. The columns depend on the model, and the app shows
an example for each one:

- **Linear regression**: at least 2 columns of numbers

  ```csv
  km,price
  15000,9100
  32000,8300
  48000,8200
  ```

- **Multiple linear regression**: at least 3 columns of numbers

  ```csv
  km,age,power,price
  15000,1,90,14100
  32000,3,75,11300
  48000,2,110,13600
  61000,6,95,9900
  ```

- **Logistic regression**: at least 1 column of numbers, and a column with the answers

  ```csv
  visits,minutes,bought
  1,3,no
  3,15,yes
  6,8,yes
  7,5,no
  ```

How to write it:

- The first line can contain the names of the columns, or data.
- Values can be separated by commas, semicolons, tabs or spaces.
- Write decimals with a point, such as `1234.5`.
- Answers can be words, such as `yes` and `no`, or numbers, such as `1` and `0`.
- Columns with other text are hidden, and the bar at the bottom says why.

### 3. Choose the columns

![The screen to choose and name the columns](columns.png)

- **Linear regression**: X is the number you know, and Y is the number to
  predict.
- **Multiple linear regression**: check all the numbers you know. Y is the number
  to predict.
- **Logistic regression**: Y is the column with the answers. It needs exactly 2
  different ones. The app guesses which one means yes, and you can change it. Then
  check the numbers you know.

You can change the names, and also change your mind about the model.
Check the table to see that your data was read correctly, then press Continue.

### 4. Train

![The app with the S-curve of a logistic regression](logistic.png)

Press Train to learn from the data. The graph shows how the model learns, from the
first step to the last one.

- **Learning rate**: the size of each training step. If training fails, try a
  smaller one. Logistic regression calculates it from your data.
- **Iterations**: the largest number of steps. Training stops earlier when the model
  does not get better anymore.
- **Regularization**: keeps the model simple, which helps with few rows and many
  inputs. 0 turns it off. See [below](#if-the-model-is-overfitting).
- **Test on new data**: checks if the model is also good on rows that it has never
  seen. See [below](#test-on-new-data).

Training runs in the background, so the window stays usable. Reset forgets the
result.

### 5. Check the result

- **R² score**: how good the estimates are. 1 is perfect, and 0 is no better than
  always answering the average.
- **Loss**: how far the estimates are from the data. 0 is perfect, and lower is
  better.
- **Accuracy**: for logistic regression, the share of right answers.
- **Log loss**: for logistic regression, how good the probabilities are. 0 is
  perfect, and always saying 50% gives 0.693.
- **Wrong yes and missed yes**: the two kinds of mistakes of logistic regression.
- **theta0**: the estimate when all the inputs are 0. **theta1** and the others: how
  much the estimate changes when an input grows by 1.

#### Test on new data

![The loss on new data goes up again, and the app says that the model is overfitting](overfitting.png)

A model can learn your rows by heart, and then be bad on new ones. This is called
overfitting. With Test on new data, the app keeps 20% of the rows, trains without
them, and compares both scores:

- **Good**: the model is almost as good on new data.
- **Overfitting**: it is much worse on new data.
- **Too simple**: it is not good on either. Try other inputs, or another model.

With fewer than 10 rows in the test, the result can be luck, and the app says so. At
the end, uncheck it and train again, so that the model learns from all your rows.

#### If the model is overfitting

Use more rows or fewer inputs, or try a regularization of 0.01, 0.1 and 1. Keep the
one with the best score on new data. If it is too strong, the model gets too simple.

#### Choose the loss

For linear regression, there are several ways to measure the errors. Choose one in the
menu: the value changes at once, without training again.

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

Type what you know. The estimated Y appears while you type, or the answer and its
probability. With one input, it is also a diamond on the graph. Estimates far away
from your data are less reliable.

### The graphs

![The estimates of a model with three inputs, next to the real values](several-inputs.png)

- **Model**: the line or the S-curve, if there is one input. With several inputs, it
  compares the estimates with the real values: the closer the points are to the line,
  the better. For logistic regression with several inputs, it counts the right and the
  wrong answers.
- **Loss**: how the errors went down during the training. If the line of new data goes
  up again, the model is overfitting.
- **Inputs**: how much each input counts, if there are several.

If two inputs say almost the same thing, such as km and miles, the estimates are
still good, but what each of them counts means little.

How to use them:

- Press Play again to repeat the animation
- Drag to move the graph
- Hold Ctrl and scroll to zoom
- Double-click to see everything again

With many rows, the graph shows about 3,000 of them. The model learns from all of them.

### Use other data

New data goes back to the screen to choose the data, and Columns to the screen to
choose the columns. Changing only the names keeps the trained model.

### Save your work

The app asks where to save each file. In WSL, it saves in the folder of the file
list instead, and replaces the file if it already exists.

| Button | What it saves | Suggested name |
| --- | --- | --- |
| Save model | The trained model, to use it again with Load model | `theta.csv` |
| Save graph | The graph that you see, as an SVG image that stays sharp at any size | `plot.svg` |
| Screenshot | A picture of the whole window | `ml-regression.png` |

A saved model can only be loaded with the same kind of model and number of inputs. The car price
programs can use models with one input.

### Settings

![The settings](settings.png)

- **Your name**: the app greets you with it. It is optional.
- **Look**: light, dark, or the same as the computer.
- **Animations**: uncheck Show animations to see everything at once.
- **Files**: whether the app remembers your last files.

### What the app remembers

The app remembers your settings, the last model, the last folder and where the last
five files are. It does not copy your files, except for data you paste: it keeps
the last one, so that you can use it again.

- Uncheck Remember, next to Recent files or in the settings, to stop remembering
  files.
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
| [`src/fitted.rs`](src/fitted.rs) | A trained model, and how it is trained |
| [`src/settings.rs`](src/settings.rs) | What the app remembers |
| [`src/preferences.rs`](src/preferences.rs) | The screen for the settings |
| [`src/graphs.rs`](src/graphs.rs) | The graphs, which draw themselves |
| [`src/animation.rs`](src/animation.rs) | How things move |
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
