# Comparison with scikit-learn

[scikit-learn](https://scikit-learn.org) is the best-known machine learning library
for Python. This program trains the same models with it and with
[`ml-regression`](../README.md), on the same data and the same computer.

## Results

Measured on 18 December 2026, on a laptop with an Intel Core i5-8350U (4 cores) and
Ubuntu in WSL, with scikit-learn 1.10.0. Each time is the
fastest of 150 trainings, because the fastest one depends the least on the other
programs of the computer.

| Model | Data | Rows | Inputs | ml-regression | scikit-learn | Loss of ml-regression | Loss of scikit-learn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear | Diabetes patients | 442 | 10 | 0.85 ms | 0.80 ms | 2859.7 | 2859.7 |
| linear | Made-up | 1,000 | 3 | 0.03 ms | 0.65 ms | 105.476 | 105.476 |
| linear | Made-up | 10,000 | 5 | 0.36 ms | 1.41 ms | 99.314 | 99.314 |
| linear | Made-up | 100,000 | 10 | 9.68 ms | 21.57 ms | 100.081 | 100.081 |
| polynomial 3 | Made-up | 1,000 | 1 | 0.02 ms | 1.77 ms | 933.44 | 933.44 |
| polynomial 3 | Made-up | 10,000 | 1 | 0.20 ms | 2.28 ms | 923.829 | 923.829 |
| polynomial 3 | Made-up | 100,000 | 1 | 2.14 ms | 9.59 ms | 921.143 | 921.143 |
| polynomial 10 | Made-up | 100,000 | 1 | 14.58 ms | 41.44 ms | 99.4852 | 99.4852 |
| logistic | Iris flowers | 100 | 4 | 0.96 ms | 6.82 ms | 0.0594927 | 0.0594985 |
| logistic | Tumors | 569 | 10 | 29.70 ms | 12.58 ms | 0.12841 | 0.128472 |
| logistic | Made-up | 1,000 | 3 | 0.32 ms | 3.50 ms | 0.559416 | 0.559416 |
| logistic | Made-up | 10,000 | 5 | 3.20 ms | 8.79 ms | 0.509019 | 0.509019 |
| logistic | Made-up | 100,000 | 10 | 28.44 ms | 140.07 ms | 0.533608 | 0.533608 |

The number after `polynomial` is the degree of the curve.

The loss is the mean squared error for linear and polynomial regression, and the log
loss for logistic regression. Lower is better, and almost the same loss means almost the same
model.

What they show:

- `ml-regression` is faster in 11 of the 13 tests.
- Both are about equally fast on the diabetes patients.
- scikit-learn is more than 2 times faster on the tumors. There, some inputs are almost
  copies of each other, such as the radius and the perimeter. Gradient descent needs
  many steps for that.
- The losses are the same, or very slightly lower with `ml-regression`.

## What is compared

- Only the training is measured, not the reading of the data.
- scikit-learn uses `LinearRegression()`, and `StandardScaler()` with
  `LogisticRegression(C=inf)`. `C=inf` turns off the penalty for large thetas, because
  `ml-regression` has none by default. For curves, it uses `MinMaxScaler((-1, 1))`,
  `PolynomialFeatures` and `LinearRegression()`. `ml-regression` scales the values in the
  same way. All the other settings are the default ones, for both.
- On small data, a part of the time of scikit-learn is Python itself.
- The diabetes, iris and tumor datasets are real, and come with scikit-learn. The
  made-up ones follow a hidden rule with some noise.

It compares three models only. scikit-learn has many more, with many more settings.

## Run it

You need Rust and Python 3. From the root of the repository:

```sh
python3 -m venv comparison/venv
comparison/venv/bin/pip install scikit-learn
comparison/venv/bin/python comparison/compare.py
```

On Windows, the folder is `Scripts` instead of `bin`. The results are different on
each computer, and change a bit each time.
