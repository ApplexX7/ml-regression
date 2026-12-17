# Comparison with scikit-learn

[scikit-learn](https://scikit-learn.org) is the best-known machine learning library
for Python. This program trains the same models with it and with
[`ml-regression`](../README.md), on the same data and the same computer.

## Results

Measured on 17 December 2026, on a laptop with an Intel Core i5-8350U (4 cores) and
Ubuntu in WSL, with scikit-learn 1.10.0. Each time is the
fastest of 150 trainings, because the fastest one depends the least on the other
programs of the computer.

| Model | Data | Rows | Inputs | ml-regression | scikit-learn | Loss of ml-regression | Loss of scikit-learn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear | Diabetes patients | 442 | 10 | 0.76 ms | 0.83 ms | 2859.7 | 2859.7 |
| linear | Made-up | 1,000 | 3 | 0.03 ms | 0.72 ms | 105.476 | 105.476 |
| linear | Made-up | 10,000 | 5 | 0.40 ms | 1.60 ms | 99.314 | 99.314 |
| linear | Made-up | 100,000 | 10 | 9.34 ms | 23.69 ms | 100.081 | 100.081 |
| logistic | Iris flowers | 100 | 4 | 1.00 ms | 6.91 ms | 0.0594927 | 0.0594985 |
| logistic | Tumors | 569 | 10 | 30.25 ms | 16.16 ms | 0.12841 | 0.128472 |
| logistic | Made-up | 1,000 | 3 | 0.32 ms | 3.94 ms | 0.559416 | 0.559416 |
| logistic | Made-up | 10,000 | 5 | 3.53 ms | 8.88 ms | 0.509019 | 0.509019 |
| logistic | Made-up | 100,000 | 10 | 30.52 ms | 149.88 ms | 0.533608 | 0.533608 |

The loss is the mean squared error for linear regression, and the log loss for
logistic regression. Lower is better, and almost the same loss means almost the same
model.

What they show:

- `ml-regression` is faster on 8 of the 9 datasets.
- scikit-learn is about 2 times faster on the tumors. There, some inputs are almost
  copies of each other, such as the radius and the perimeter. Gradient descent needs
  many steps for that.
- The losses are the same, or very slightly lower with `ml-regression`.

## What is compared

- Only the training is measured, not the reading of the data.
- scikit-learn uses `LinearRegression()`, and `StandardScaler()` with
  `LogisticRegression(C=inf)`. `C=inf` turns off the penalty for large thetas, because
  `ml-regression` has none. All the other settings are the default ones, for both.
- On small data, a part of the time of scikit-learn is Python itself.
- The diabetes, iris and tumor datasets are real, and come with scikit-learn. The
  made-up ones follow a hidden rule with some noise.

It compares two models only. scikit-learn has many more, with many more settings.

## Run it

You need Rust and Python 3. From the root of the repository:

```sh
python3 -m venv comparison/venv
comparison/venv/bin/pip install scikit-learn
comparison/venv/bin/python comparison/compare.py
```

On Windows, the folder is `Scripts` instead of `bin`. The results are different on
each computer, and change a bit each time.
