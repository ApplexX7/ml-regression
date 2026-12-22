# Comparison with scikit-learn

[scikit-learn](https://scikit-learn.org) is the best-known machine learning library
for Python. This program trains the same models with it and with
[`ml-regression`](../README.md), on the same data and the same computer.

## Results

Measured on 22 December 2026, on a laptop with an Intel Core i5-8350U (4 cores) and
Ubuntu in WSL, with scikit-learn 1.10.0. Each time is the
fastest of 150 trainings, because the fastest one depends the least on the other
programs of the computer.

| Model | Data | Rows | Inputs | ml-regression | scikit-learn | Loss of ml-regression | Loss of scikit-learn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear | Diabetes patients | 442 | 10 | 0.89 ms | 0.84 ms | 2859.7 | 2859.7 |
| linear | Made-up | 1,000 | 3 | 0.03 ms | 0.71 ms | 105.476 | 105.476 |
| linear | Made-up | 10,000 | 5 | 0.39 ms | 1.58 ms | 99.314 | 99.314 |
| linear | Made-up | 100,000 | 10 | 9.74 ms | 21.59 ms | 100.081 | 100.081 |
| polynomial 3 | Made-up | 1,000 | 1 | 0.02 ms | 1.70 ms | 933.44 | 933.44 |
| polynomial 3 | Made-up | 10,000 | 1 | 0.19 ms | 2.28 ms | 923.829 | 923.829 |
| polynomial 3 | Made-up | 100,000 | 1 | 2.22 ms | 9.46 ms | 921.143 | 921.143 |
| polynomial 10 | Made-up | 100,000 | 1 | 14.30 ms | 42.16 ms | 99.4852 | 99.4852 |
| logistic | Iris flowers | 100 | 4 | 0.91 ms | 6.72 ms | 0.0594927 | 0.0594985 |
| logistic | Tumors | 569 | 10 | 29.90 ms | 11.26 ms | 0.12841 | 0.128472 |
| logistic | Made-up | 1,000 | 3 | 0.31 ms | 3.49 ms | 0.559416 | 0.559416 |
| logistic | Made-up | 10,000 | 5 | 3.36 ms | 8.02 ms | 0.509019 | 0.509019 |
| logistic | Made-up | 100,000 | 10 | 27.74 ms | 120.55 ms | 0.533608 | 0.533608 |
| multiclass | Iris flowers | 150 | 4 | 1.47 ms | 8.91 ms | 0.153265 | 0.153256 |
| multiclass | Wines | 178 | 13 | 4.51 ms | 10.20 ms | 0.0445369 | 0.0446158 |
| multiclass | Handwritten digits | 1,797 | 61 | 566.72 ms | 155.36 ms | 0.141345 | 0.141218 |
| multiclass | Made-up | 100,000 | 10 | 962.41 ms | 681.63 ms | 0.0894525 | 0.089431 |

The number after `polynomial` is the degree of the curve.

`multiclass` is multi-class logistic regression, which chooses one group out of several.

The loss is the mean squared error for linear and polynomial regression, and the log
loss for logistic and multi-class regression. Lower is better, and almost the same loss means almost the same
model.

What they show:

- `ml-regression` is faster in 13 of the 17 tests.
- Both are about equally fast on the diabetes patients.
- scikit-learn is faster with several groups when there are many rows or many inputs:
  about 4 times on the handwritten digits, and 1.4 times on the 100,000 made-up rows. It
  needs fewer steps there.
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
  same way. For several groups, both use the same regularization, because some of these
  datasets have no best model without it: 0.01 in `ml-regression`, and
  `C = 1 / (0.01 * rows)` in scikit-learn. All the other settings are the default ones,
  for both.
- On small data, a part of the time of scikit-learn is Python itself.
- The diabetes, iris, tumor, wine and digit datasets are real, and come with
  scikit-learn. The pixels that are 0 in every image of the digits are left out, because
  an input that never changes cannot be learned. The
  made-up ones follow a hidden rule with some noise.

It compares four models only. scikit-learn has many more, with many more settings.

## Run it

You need Rust and Python 3. From the root of the repository:

```sh
python3 -m venv comparison/venv
comparison/venv/bin/pip install scikit-learn
comparison/venv/bin/python comparison/compare.py
```

On Windows, the folder is `Scripts` instead of `bin`. The results are different on
each computer, and change a bit each time.
