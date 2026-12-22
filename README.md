<p align="center">
  <img src="app/icons/256x256.png" width="128" alt="The icon of ML Regression: a graph on a yellow background">
</p>

<h1 align="center">ML Regression</h1>

<p align="center">
  Learn from your data and predict numbers, with or without writing code.
</p>

<p align="center">
  <a href="https://github.com/ApplexX7/ml-regression/releases/latest"><img src="https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FApplexX7%2Fml-regression%2Fmain%2Fapp%2FCargo.toml&amp;query=%24.package.version&amp;prefix=v&amp;label=app&amp;color=FACC15" alt="App version"></a>
  <a href="https://crates.io/crates/ml-regression"><img src="https://img.shields.io/crates/v/ml-regression?label=crates.io&amp;logo=rust&amp;color=E6522C" alt="crates.io version"></a>
  <a href="https://rustup.rs"><img src="https://img.shields.io/badge/Rust-1.95%2B-CE7B4C?logo=rust" alt="Rust 1.95 or newer"></a>
  <a href="https://github.com/emilk/egui"><img src="https://img.shields.io/badge/egui-0.38-4A90D9" alt="egui 0.38"></a>
  <a href="#license"><img src="https://img.shields.io/crates/l/ml-regression?color=2EA44F" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#the-app">The app</a> ·
  <a href="#the-library">The library</a> ·
  <a href="https://docs.rs/ml-regression">API documentation</a> ·
  <a href="https://github.com/ApplexX7/ml-regression/releases">Releases</a>
</p>

ML Regression is a machine learning project in Rust. Give it examples, such
as the size and the price of some houses, and it learns how the numbers depend on
each other. Then it can estimate the price of a house it has never seen. It can also
answer yes or no, such as whether a customer will buy, or choose between several
groups, such as the kind of a flower.

There are three ways to use it:

- 📈 **[The app](#install-the-app)**, for everybody: open a file, press Train, read
  the prediction
- 📚 **[The library](#the-library)**, for Rust programs: published on
  [crates.io](https://crates.io/crates/ml-regression) as `ml-regression`
- 💻 **[The command line](#the-car-price-example)**, to learn how it works: four small
  example programs

Five models are available, and [more are planned](#to-do):

- **Linear regression** predicts a number from one value.
- **Multiple linear regression** predicts a number from several values.
- **Polynomial regression** predicts a number from one value, with a curve.
- **Logistic regression** predicts yes or no, with a probability.
- **Multi-class logistic regression** chooses one group out of several, with a
  probability for each.

All are trained with gradient descent. The algorithm is written in this project,
without another machine learning library, so you can read all of it in
[`src`](src).

## Contents

Click a row to open or close it.

<details>
<summary>📦 <b>Install the app</b></summary>

- ⬇️ [All the downloads](#install-the-app)
- <img src=".github/icons/windows.svg" width="16" height="16" alt=""> [Windows](#windows)
- <img src=".github/icons/apple.svg" width="16" height="16" alt=""> [macOS](#macos)
- <img src=".github/icons/homebrew.svg" width="16" height="16" alt=""> [Homebrew](#homebrew)
- <img src=".github/icons/linux.svg" width="16" height="16" alt=""> [Linux](#linux)
- <img src=".github/icons/ubuntu.svg" width="16" height="16" alt=""> <img src=".github/icons/debian.svg" width="16" height="16" alt=""> [Ubuntu and Debian](#ubuntu-and-debian)
- <img src=".github/icons/rust.svg" width="16" height="16" alt=""> [With Rust](#with-rust)
- ⚠️ [If your system shows a warning](#if-your-system-shows-a-warning)
- 🔄 [Update the app](#update-the-app)

</details>

<details>
<summary>📈 <b>Use the app</b></summary>

- 👀 [What it does](#the-app)
- 🖼️ [Guide with pictures](app/README.md#use-it)

</details>

<details>
<summary>📚 <b>Use the library</b></summary>

- 🦀 [About the library](#the-library)
- ➕ [Add it to your project](#add-it-to-your-project)
- 🧭 [Choose a model](#choose-a-model)
- 📈 [Linear regression](#linear-regression)
- 🔢 [Several inputs](#several-inputs)
- 〰️ [Polynomial regression](#polynomial-regression)
- ✅ [Logistic regression](#logistic-regression)
- 🌸 [Several groups](#several-groups)
- 📏 [Measure a linear model](#measure-a-linear-model)
- 🎯 [Measure a logistic model](#measure-a-logistic-model)
- 🔁 [Test on new data](#test-on-new-data)
- 📉 [See the loss during training](#see-the-loss-during-training)
- 🖼️ [Draw graphs](#draw-graphs)
- 🎛️ [Change the settings](#change-the-settings)
- ⚡ [Speed](#speed)
- 🧩 [Optional features](#optional-features)

</details>

<details>
<summary>🚗 <b>The car price example</b></summary>

- 📊 [About the example](#the-car-price-example)
- 💻 [Run it](#run-it)

</details>

<details>
<summary>🛠️ <b>Development</b></summary>

- 🧭 [What you need](#development)
- 🚀 [Start](#start)
- 🏗️ [How the project is built](#how-the-project-is-built)
- 🧪 [Run the tests](#run-the-tests)
- 🤝 [Contributing](#contributing)

</details>

<details>
<summary>🗂️ <b>Resources</b></summary>

- 📖 [All the documentation](#documentation)
- ✨ [What's new](#whats-new)
- 💡 [What you can use it for](#what-you-can-use-it-for)
- 🔒 [Security](#security)
- ⚖️ [License](#license)
- 📝 [To do](#to-do)

</details>

## Install the app

- <img src=".github/icons/windows.svg" width="16" height="16" alt=""> **Windows 10 or 11**:
  [installer](https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-windows-x64.exe)
  or [PowerShell](#windows)
- <img src=".github/icons/apple.svg" width="16" height="16" alt=""> **macOS 11 or newer**:
  [disk image](https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-macos.dmg),
  [Homebrew](#homebrew) or [curl](#macos)
- <img src=".github/icons/linux.svg" width="16" height="16" alt=""> **Linux, 64-bit Intel or AMD**:
  [package for Debian and Ubuntu](https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-linux-amd64.deb),
  [AppImage](https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-linux-x86_64.AppImage),
  [curl](#linux) or [apt](#ubuntu-and-debian)

Afterwards, open **ML Regression** from your list of apps.

### Windows

Download the
[installer](https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-windows-x64.exe)
and open it, or use PowerShell:

```powershell
cd $env:TEMP
curl.exe -fLO https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-windows-x64.exe
.\ML-Regression-windows-x64.exe
```

To remove the app, use Settings > Apps.

### macOS

Open the [disk image](https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-macos.dmg)
and drag the app to Applications, or use a terminal:

```sh
curl -fsSL https://raw.githubusercontent.com/ApplexX7/ml-regression/main/install.sh | sh
```

To remove the app, move it to the Trash.

### Homebrew

On macOS, with [Homebrew](https://brew.sh):

```sh
brew install --cask applexx7/tap/ml-regression
```

To remove the app, use `brew uninstall --cask ml-regression`.

### Linux

![A terminal that installs the app with one command, then opens it](app/install.svg)

On Ubuntu 22.04 or another system that is at least as recent. It does not need
`sudo`:

```sh
curl -fsSL https://raw.githubusercontent.com/ApplexX7/ml-regression/main/install.sh | sh
```

To remove the app:

```sh
curl -fsSL https://raw.githubusercontent.com/ApplexX7/ml-regression/main/install.sh | sh -s -- --uninstall
```

### Ubuntu and Debian

The command for Linux works here too. With apt:

```sh
curl -fLO https://github.com/ApplexX7/ml-regression/releases/latest/download/ML-Regression-linux-amd64.deb
sudo apt install ./ML-Regression-linux-amd64.deb
```

To remove the app, use `sudo apt remove ml-regression`.

### With Rust

This builds the app on your computer, which takes a few minutes. It is also the
way for computers without an installer, such as Linux on ARM:

```sh
cargo install --locked --git https://github.com/ApplexX7/ml-regression ml-regression-app
ml-regression-app
```

### If your system shows a warning

The app is not signed with a paid certificate, so Windows and macOS do not know
its developer. If you trust this project:

- **Windows**: choose More info, then Run anyway.
- **macOS**: try to open the app once, then go to System Settings > Privacy &
  Security and choose Open Anyway.

To check a download yourself, compare its SHA-256 with `checksums.txt` in the
[release](https://github.com/ApplexX7/ml-regression/releases/latest).

### Update the app

The app does not update itself. Install the new version in the same way as the
first one. With Homebrew, use `brew upgrade --cask ml-regression`.

## What's new

The app and the library have their own versions.

**Library 1.4.9**:

- An input that has the same value in every row gets no effect (a theta of 0), instead
  of stopping the training. Such an input often happens in a part of the data, for
  example in [cross-validation](#test-on-new-data).

**Library 1.4.8**:

- [Multi-class logistic regression](#several-groups): chooses one group out of several,
  such as the kind of a flower, with a probability for each group
- [Graphs](#draw-graphs) of the groups, and of the mistakes of the model

Code written for earlier versions works without changes.

**App 0.2.1**:

- [Polynomial regression](app/README.md#1-choose-a-model), with a slider for the degree
- [Test 5 times](app/README.md#test-5-times), and Find the best degree of a curve
- [Multi-class logistic regression](app/README.md#the-graphs), with the probability of
  each group, the area of each group, and the right and wrong answers
- An input that never changes gets no effect, and the app says so

**App 0.2.0**:

- Logistic regression, also for columns with words such as yes and no
- Test on new data: the app tells if the model is good, overfitting or too simple
- Graphs of the loss and of how much each input counts
- The graphs draw themselves and show how the model learns
- Settings: your name, light or dark, and animations on or off

All versions are described in the
[releases](https://github.com/ApplexX7/ml-regression/releases).

## The app

![The app, with the data, the regression line and a prediction](app/screenshot.png)

- Five models: linear, multiple linear and polynomial regression, logistic regression
  for yes or no, and multi-class logistic regression for several groups
- Open a CSV or text file, or paste cells from a spreadsheet
- Watch how the model learns, on a graph that draws itself
- Type what you know, and get the estimate or the answer at once
- Check if the model is also good on data that it has never seen, once or 5 times
- See which inputs count the most
- Save the model, the graph or a picture of the window

It works without the internet, and your data stays on your computer. The
[guide of the app](app/README.md) explains each screen.

## What you can use it for

Any data where you want to predict a number, yes or no, or a group, from other
numbers:

- **Marketing**: sales from ad budgets
- **Real estate**: the price of a home from its size and number of rooms
- **Education**: an exam score from the hours studied
- **Energy**: the electricity used from the outside temperature
- **Cars**: the fuel use from the speed, which goes down and then up again
- **Shops**: whether a customer will buy, from the visits and the time spent
- **Medicine**: whether a tumor is benign, from its measurements
- **Nature**: the kind of a flower, from the size of its petals

It has some limits:

- Inputs must be numbers. Text has to be converted first, for example to 0 or 1.
- A curve can only use one input. With several inputs, the models learn effects that
  always go in the same direction. If the real effect goes up and then down, the model
  is not good. A low R² score can be a sign of that.
- Groups are separated by straight borders. Groups that are mixed together, or that
  surround each other, need models that are not here yet, such as a decision tree.

## The library

For Rust programs. It has no dependencies by default.

### Add it to your project

```sh
cargo add ml-regression
```

### Choose a model

- **You want a number, from one value**: [linear regression](#linear-regression),
  with `fit`
- **You want a number, from several values**:
  [multiple linear regression](#several-inputs), with `fit_multi`
- **You want a number, and the data follows a curve**:
  [polynomial regression](#polynomial-regression), with `fit_polynomial`
- **You want yes or no**: [logistic regression](#logistic-regression), with
  `fit_logistic`
- **You want one group out of several**: [multi-class logistic regression](#several-groups),
  with `fit_multiclass`

All of them work in the same way: a `Trainer` learns from your data and returns a
model, then the model answers for new values.

### Linear regression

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

- `Trainer::fit(&x, &y)` trains and returns a `Model`
- `Model::estimate(x)` returns `theta0 + (theta1 * x)`
- `Model::r_squared(&x, &y)` returns the R² score: 1 is a perfect fit
- `Model::loss(loss, &x, &y)` returns the errors of the model: 0 is a perfect fit.
  See [Measure a linear model](#measure-a-linear-model)

### Several inputs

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

It returns a `MultiModel`, with the same scores as `Model`.

If two inputs are almost proportional to each other, training needs many more
iterations, and their separate thetas mean little.

### Polynomial regression

`fit_polynomial` draws a curve through the data instead of a straight line. The last
number is the degree, which is how much the curve can bend:

```rust
use ml_regression::{Error, Trainer};

fn main() -> Result<(), Error> {
    // The speed of a car, and the meters it needs to stop.
    let speeds = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
    let meters = [8.0, 20.0, 36.0, 57.0, 81.0, 110.0];

    let model = Trainer::new().fit_polynomial(&speeds, &meters, 2)?;

    println!("{}", model.estimate(90.0));
    println!("{}", model.r_squared(&speeds, &meters)?);
    Ok(())
}
```

- Degree 1 is a line, 2 has one bend, and 3 has up to two. The highest is 20.
- Start with 2 or 3. With a high degree, the curve learns the data by heart and gets
  bad on [new data](https://docs.rs/ml-regression/latest/ml_regression/#is-the-model-good).
- Only use it for values close to your data. Further away, a curve quickly goes far up
  or down.
- If one value is very far from all the others, only low degrees are possible. With one
  value at 1000 and the rest between 0 and 1, the highest is 3. Check if it is a mistake
  in the data. The error tells you the highest degree you can use.

It returns a `PolynomialModel`, with the same scores as `Model`.

### Logistic regression

`fit_logistic` learns to answer yes or no. In the data, an answer is `1` for yes and
`0` for no. Each row can have one or several inputs:

```rust
use ml_regression::{Error, Trainer};

fn main() -> Result<(), Error> {
    // Visits to a shop and minutes spent there, and whether the customer bought.
    let customers = [[1.0, 3.0], [2.0, 12.0], [3.0, 4.0], [3.0, 15.0], [6.0, 8.0], [7.0, 5.0], [8.0, 10.0]];
    let bought = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];

    let model = Trainer::new().fit_logistic(&customers, &bought)?;

    // A new customer, with 5 visits and 9 minutes.
    let customer = [5.0, 9.0];
    println!("{}", model.predict(&customer)?); // true for yes, false for no
    println!("{:.0}%", model.probability(&customer)? * 100.0); // the chance of yes
    Ok(())
}
```

What the data needs:

- Only `0` and `1` as answers, and at least one of each
- At least 2 rows, without empty values
- Numbers as inputs. A column cannot have the same value in every row

`predict` says yes from a probability of 50% on. For another limit, compare
`probability` with it.

If an input separates the answers perfectly, such as yes for everybody above 5
visits, there is no best model: more training only brings the probabilities closer
to 0% and 100%. The answers are still good, but the thetas mean little.

### Several groups

`fit_multiclass` chooses one group out of several. The groups can be words, whole
numbers or your own type, such as an enum:

```rust
use ml_regression::{Error, Trainer};

fn main() -> Result<(), Error> {
    // The length and the width of the petals of some iris flowers.
    let petals = [[1.4, 0.2], [1.3, 0.2], [4.7, 1.4], [4.5, 1.5], [6.0, 2.5], [5.9, 2.1]];
    let kinds = ["setosa", "setosa", "versicolor", "versicolor", "virginica", "virginica"];

    let model = Trainer::new().fit_multiclass(&petals, &kinds)?;

    // A new flower.
    println!("{}", model.predict(&[5.0, 1.7])?);
    // The chance of each kind, in the order of model.groups.
    println!("{:?}", model.probabilities(&[5.0, 1.7])?);

    let matrix = model.confusion_matrix(&petals, &kinds)?;
    println!("{}", matrix.accuracy());
    Ok(())
}
```

- It needs at least two groups, and each one should have several rows.
- `confusion_matrix` counts which groups the model mixes up, with `precision` and
  `recall` for each group.
- `read_csv_groups` reads a column of words from a CSV file.
- For yes or no, `fit_logistic` does the same with one probability.

### Measure a linear model

A loss tells how far the estimates are from the real values. 0 is perfect, and
lower is better. There are five, and `Rmse` is the default:

```rust
use ml_regression::{Error, Loss, Trainer};

fn main() -> Result<(), Error> {
    let sizes = [30.0, 50.0, 80.0, 100.0];
    let prices = [110.0, 150.0, 260.0, 290.0];
    let model = Trainer::new().fit(&sizes, &prices)?;

    // The default, RMSE: a typical error, in the unit of the price.
    println!("{}", model.loss(Loss::default(), &sizes, &prices)?);

    // Another one.
    println!("{}", model.loss(Loss::Mae, &sizes, &prices)?);

    // All of them, with their names.
    for &loss in Loss::ALL {
        println!("{loss}: {}", model.loss(loss, &sizes, &prices)?);
    }
    Ok(())
}
```

In this table, the error of a row is `estimate - y`. The examples are for three
rows with the errors 100, -200 and 300.

| Loss | What it does | Example | Use it when |
| --- | --- | --- | --- |
| `Loss::Rmse` | Square root of the MSE | 216 | You are not sure. It is in the unit of `y`, and large errors count more |
| `Loss::Mae` | Averages the errors, without their sign | 200 | A few extreme values should not count too much. It is in the unit of `y` |
| `Loss::Mse` | Averages the squared errors | 46,667 | You want the number that training lowers, for example to compare it with another tool |
| `Loss::L1` | Adds the errors, without their sign | 600 | You need the total error, such as the total money lost |
| `Loss::L2` | Adds the squared errors | 140,000 | You need the total squared error, for example for your own formulas |

Good to know:

- `L1` and `L2` are totals, so they grow with the number of rows. To compare
  datasets of different sizes, use `Rmse`, `Mae` or `Mse`.
- The loss only measures a model. Training always lowers the mean squared error,
  so choosing another loss does not change the model.
- To know how good the estimates are for new data, measure the loss on rows that
  were not used for training.

A `MultiModel` has the same method, with rows of inputs:
`model.loss(Loss::Mae, &rows, &y)`.

### Measure a logistic model

```rust
use ml_regression::{Error, Trainer};

fn main() -> Result<(), Error> {
    let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let model = Trainer::new().fit_logistic(&visits, &bought)?;

    println!("{}", model.accuracy(&visits, &bought)?);
    println!("{}", model.log_loss(&visits, &bought)?);

    let matrix = model.confusion_matrix(&visits, &bought)?;
    println!("{} wrong yes, {} missed yes", matrix.false_yes, matrix.false_no);
    println!("{:?} {:?}", matrix.precision(), matrix.recall());
    Ok(())
}
```

- **Accuracy**: the share of correct answers, from 0 to 1. Be careful if one answer
  is rare: when 95 of 100 answers are no, a model that always says no has 0.95.
- **Log loss**: how good the probabilities are. This is what training lowers. 0 is
  perfect, and always saying 50% gives 0.693. A row costs 0.105 if the model gave
  90% to the right answer, but 2.303 if it gave 10%: being sure and wrong costs the
  most.
- **Confusion matrix**: counts the right yes (`true_yes`), the right no (`true_no`),
  the wrong yes (`false_yes`) and the missed yes (`false_no`).
- **Precision**: when the model says yes, how often it is right. Look at it when a
  wrong yes is costly, such as a good email in the spam folder.
- **Recall**: how many of the real yes it finds. Look at it when a missed yes is
  costly, such as an illness.

The five losses for linear regression do not fit here, because they measure the
distance between two numbers.

### Test on new data

A model can be good on its training data and bad on new data.
Cross-validation finds out: it cuts the data into parts, and tests on each of them
once, with a model that has never seen it.

```rust
use ml_regression::{Error, Folds, Loss, Trainer};

fn main() -> Result<(), Error> {
    let sizes = [30.0, 42.0, 50.0, 58.0, 65.0, 71.0, 80.0, 88.0, 95.0, 120.0];
    let prices = [105.0, 140.0, 158.0, 190.0, 201.0, 228.0, 251.0, 270.0, 302.0, 371.0];

    let errors = Folds::new(&sizes, &prices, 5)?.scores(|data| {
        let model = Trainer::new().fit(&data.train_x, &data.train_y)?;
        model.loss(Loss::Mae, &data.test_x, &data.test_y)
    })?;
    println!("{errors:.1}"); // the mean of the 5 errors ± their deviation
    Ok(())
}
```

- It works with all the models, and with any score or loss.
- For yes or no, use `Folds::balanced`: each part then has the same share of yes.
- To find the best degree or regularization, compare the mean for each one. The
  [documentation of `Folds`](https://docs.rs/ml-regression/latest/ml_regression/struct.Folds.html)
  has an example.

For one quick test, `Split` keeps some rows apart, such as 20%.

### See the loss during training

There are two ways to get the loss of a model. Both give the same model:

- **Only the last one**: train as usual, then ask the model, as above. This is the
  fastest.
- **The one of every step**, to see how the model learns: use `fit_with_losses`,
  `fit_multi_with_losses` or `fit_logistic_with_losses`.

```rust
use ml_regression::{Error, Trainer};

fn main() -> Result<(), Error> {
    let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];

    let (model, losses) = Trainer::new().fit_logistic_with_losses(&visits, &bought)?;
    for (step, loss) in losses.iter().enumerate() {
        println!("step {step}: {loss}");
    }
    println!("{model:?}");
    Ok(())
}
```

The list starts with the loss before training. It contains the mean squared error
for linear regression, and the log loss for logistic regression. Linear regression
takes the same time with it. Logistic regression takes 2 to 3 times longer.

### Draw graphs

With the feature `plot`, `Plot` draws graphs as SVG images, which you can save in a
file or show on a web page:

- `to_svg`: the data and the line of a linear regression with one input
- `multi_to_svg`: the estimates and the real values of a linear regression with
  several inputs
- `polynomial_to_svg`: the data and the curve of a polynomial regression
- `logistic_to_svg`: the data and the S-curve of a logistic regression with one input
- `groups_to_svg`, `probabilities_to_svg` and `matrix_to_svg`: the groups of a
  multi-class model, their probabilities, and its mistakes
- `loss_to_svg`: how the loss goes down during training, for all the models
- `scores_to_svg`: the scores of several choices, to find the best one
- In 3D: `plane_3d_to_svg` and `logistic_3d_to_svg` draw a model with two inputs as a
  surface, and `loss_3d_to_svg` draws the loss as a bowl, with the path of the training
- `data_color` and `model_color` change the colors, with a name such as `teal` or a
  code such as `#2A9D8F`

The [documentation of `Plot`](https://docs.rs/ml-regression/latest/ml_regression/struct.Plot.html)
has an example for each graph, and explains how to read it.

### Change the settings

```rust
let trainer = Trainer::new()
    .learning_rate(0.1)
    .iterations(10_000)
    .threads(1);
```

- `learning_rate` is the size of each step. The default is 0.1 for linear
  regression. Logistic regression calculates the best one from your data, so you
  usually do not need to set it.
- `iterations` is the largest number of steps, 10,000 by default. Training stops
  earlier when the model does not change or get better anymore.
- `regularization` keeps the model simple, against overfitting. It is off by default.
  The [documentation](https://docs.rs/ml-regression/latest/ml_regression/#is-the-model-good)
  explains how to see if you need it.
- `threads` is the number of processor cores for logistic regression. By default, it
  uses up to 4 if there is a lot of data. The result is the same with any number.

### Speed

The same data on the same computer, compared with
[scikit-learn](https://scikit-learn.org), the best-known library for Python:

| Model | Data | Rows | Inputs | ml-regression | scikit-learn |
| --- | --- | --- | --- | --- | --- |
| Linear | Diabetes patients | 442 | 10 | 0.91 ms | 0.80 ms |
| Linear | Made-up | 1,000 | 3 | 0.03 ms | 0.75 ms |
| Linear | Made-up | 10,000 | 5 | 0.39 ms | 1.55 ms |
| Linear | Made-up | 100,000 | 10 | 10.04 ms | 24.33 ms |
| Polynomial, degree 3 | Made-up | 1,000 | 1 | 0.02 ms | 1.80 ms |
| Polynomial, degree 3 | Made-up | 10,000 | 1 | 0.17 ms | 2.45 ms |
| Polynomial, degree 3 | Made-up | 100,000 | 1 | 2.15 ms | 9.73 ms |
| Polynomial, degree 10 | Made-up | 100,000 | 1 | 15.00 ms | 43.80 ms |
| Logistic | Iris flowers | 100 | 4 | 0.97 ms | 7.16 ms |
| Logistic | Tumors | 569 | 10 | 31.71 ms | 11.75 ms |
| Logistic | Made-up | 1,000 | 3 | 0.34 ms | 4.06 ms |
| Logistic | Made-up | 10,000 | 5 | 3.32 ms | 8.83 ms |
| Logistic | Made-up | 100,000 | 10 | 29.41 ms | 125.75 ms |
| Multi-class | Iris flowers | 150 | 4 | 1.62 ms | 9.29 ms |
| Multi-class | Wines | 178 | 13 | 4.64 ms | 8.75 ms |
| Multi-class | Handwritten digits | 1,797 | 64 | 607.02 ms | 164.41 ms |
| Multi-class | Made-up | 100,000 | 10 | 1018.79 ms | 609.19 ms |

Both give almost the same models. These are the times to train, on a laptop with an
Intel Core i5-8350U, with scikit-learn 1.10.0. They are different on each computer,
and on small data, a part of the time of scikit-learn is Python itself.

Both are equally fast on the diabetes patients. scikit-learn is faster on the tumors, where the inputs are almost copies of each
other, and with several groups on the digits and on 100,000 rows. It also has many more models and settings. The
[comparison](comparison/README.md) has all the results, and the program to repeat
them.

How it is fast:

- Linear and polynomial regression read the data once, to make a small summary. The steps then use
  the summary, so they take the same time for ten rows and for a million.
- Logistic regression uses momentum: each step also follows the direction of the
  one before, so it needs far fewer of them. With a lot of data, it uses several
  processor cores.

### Optional features

- `csv` reads datasets, and saves and loads all the models. It uses the crate `csv`.
  For several inputs, `read_csv_multi("campaigns.csv", &["tv", "online"], "sales")`
  reads the rows and `y` from a file
- `plot` [draws graphs](#draw-graphs) as SVG images. It uses the crate `plotters`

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

## The car price example

The [`car-price`](car-price/README.md) folder is a complete example for the
command line: four small programs that estimate the price of a car from its
mileage. Its README explains how to run them, how the training works and which
functions of the library they use.

![The cars as points, with the regression line](car-price/graph.svg)

### Run it

![A terminal that trains the model, then estimates the price of a car with 70,000 km](car-price/terminal.svg)

First get the code, and the small dataset from
[the README of the example](car-price/README.md#run-it):

```sh
git clone https://github.com/ApplexX7/ml-regression
cd ml-regression
```

Then run the programs, `train` first:

```sh
cargo run --bin train      # learns from the data and saves the result
cargo run --bin predict    # asks for a mileage and estimates the price
cargo run --bin plot       # draws the cars and the line
cargo run --bin precision  # shows how good the estimates are
```

## Development

This chapter is for people who want to change the project or add to it. You need
[Rust](https://rustup.rs) 1.95 or newer.

### Start

```sh
git clone https://github.com/ApplexX7/ml-regression
cd ml-regression
cargo test
cargo run -p ml-regression-app
```

The first build of the app takes a while, because its window library is large.

### How the project is built

```text
ml-regression
├── src                  The library
│   ├── lib.rs           The trainer, and the model with one input
│   ├── multi.rs         The model with several inputs
│   ├── polynomial.rs    Polynomial regression: the curve and its training
│   ├── linear.rs        Gradient descent for these three models
│   ├── logistic.rs      Logistic regression: the model, its scores and its training
│   ├── multiclass.rs    Multi-class logistic regression, with the same training
│   ├── loss.rs          The five losses
│   ├── split.rs         Training data and test data, to find overfitting
│   ├── folds.rs         Cross-validation: a test on each part of the data
│   ├── math.rs          Fast calculations on long lists of numbers
│   ├── file.rs          CSV files and saved models
│   ├── plot.rs          The graphs as SVG images
│   └── error.rs         What can go wrong
├── app                  The app, which uses the library
│   ├── src              The screens, the actions and their tests
│   ├── icons            The icon, in the formats of each system
│   └── homebrew         The file that installs the app with Homebrew
├── car-price            The example for the command line
│   └── src/bin          train, predict, plot and precision
├── comparison           Compares the library with scikit-learn
├── .github/workflows    The tests and the installers, which GitHub runs
├── install.sh           Installs the app on Linux and macOS
└── Cargo.toml           The version and the dependencies of the library
```

The window of the app is made with [egui](https://github.com/emilk/egui). The
[guide of the app](app/README.md#the-code) describes each of its files.

The app and the example contain no machine learning of their own: the library
does all of it. A new model therefore starts in `src`, and then gets an entry in
the app.

### Run the tests

These are the checks that every change must pass:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test -p ml-regression
```

- `cargo fmt` finds code that does not have the standard format
- `cargo clippy` finds common mistakes. A warning counts as an error
- `cargo test --workspace` tests the library, the app, the example programs and the
  examples of the API documentation
- `cargo test -p ml-regression` tests the library without its optional features

GitHub runs them again on Linux, Windows and macOS for every pull request. If the
app changed, it also builds the installers and installs them on each system.

### Contributing

Bug reports, ideas, documentation and code are all welcome.

1. Choose something from the [to-do list](#to-do), or open an
   [issue](https://github.com/ApplexX7/ml-regression/issues) with your idea.
2. Fork the repository and create a branch.
3. Make your change, with tests, and run the checks above.
4. Open a pull request that explains what you changed and why.

The [contributing guide](https://github.com/ApplexX7/ml-regression/blob/main/CONTRIBUTING.md)
has the rules for the code and explains how releases are made.

## Documentation

- 📈 **[Guide of the app](app/README.md)**: each screen, with pictures, and what the
  app remembers
- 📚 **[API documentation](https://docs.rs/ml-regression)**: every function, setting
  and error of the library
- 🚗 **[Car price example](car-price/README.md)**: how to run the programs, and how
  the training works
- 🤝 **[Contributing guide](https://github.com/ApplexX7/ml-regression/blob/main/CONTRIBUTING.md)**:
  how to report a bug, change the code and make a release
- 🔒 **[Security policy](https://github.com/ApplexX7/ml-regression/blob/main/SECURITY.md)**: how
  to report a security problem, and what happens with your data
- 🏷️ **[Releases](https://github.com/ApplexX7/ml-regression/releases)**: what changed in
  each version

## Security

To report a security problem, do not open a public issue. Follow the
[security policy](https://github.com/ApplexX7/ml-regression/blob/main/SECURITY.md), which also explains what the
project does with your data.

## License

[MIT](LICENSE)

## To do

What we plan to add next:

- [ ] The 3D graphs in the app
- [ ] A version of the app for the terminal, built with
  [Ratatui](https://ratatui.rs)
- [ ] A command-line toolkit: one command to train a model on your data, predict,
  measure the model and draw its graphs, without writing code
- [ ] Edit the data in a table, inside the app
- [ ] More machine learning models:
  - [ ] Decision tree
  - [ ] Random forest
  - [ ] K-means, to find rows that look alike
  - [ ] Support vector machine (SVM), another way to sort rows into groups
