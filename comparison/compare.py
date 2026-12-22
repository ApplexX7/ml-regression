"""Compares ml-regression with scikit-learn, on the same data and the same computer.

Run it from the root of the repository, see comparison/README.md.
"""

import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

# The fastest run counts, because it depends the least on the other programs.
RUNS = 50
random = np.random.default_rng(1)


def made_up(rows, inputs):
    """Inputs on different scales, and a hidden rule with some noise."""
    x = random.normal(size=(rows, inputs))
    z = x @ random.uniform(-1, 1, inputs) + 0.3
    number = 50 * z + random.normal(size=rows) * 10
    answer = (random.random(rows) < 1 / (1 + np.exp(-z))).astype(float)
    return x * random.uniform(1, 1000, inputs) + 50, number, answer


def made_up_curve(rows):
    """One input, and a wave with some noise."""
    x = random.uniform(0, 10, rows)
    return x[:, None], 50 * np.sin(x) + random.normal(size=rows) * 10


def made_up_groups(rows, groups, inputs):
    """Points around a center for each group, on different scales."""
    centers = random.normal(size=(groups, inputs)) * 2
    y = random.integers(0, groups, rows)
    x = centers[y] + random.normal(size=(rows, inputs)) * 1.5
    return x * random.uniform(1, 100, inputs) + 10, y.astype(float)


diabetes, cancer, iris = load_diabetes(), load_breast_cancer(), load_iris()
wine, digits = load_wine(), load_digits()
# Some pixels are 0 in every image. An input that never changes cannot be learned, so
# ml-regression refuses it, and it is left out for both.
pixels = digits.data[:, digits.data.std(0) > 0]
small, medium, large = made_up(1_000, 3), made_up(10_000, 5), made_up(100_000, 10)
curves = {rows: made_up_curve(rows) for rows in (1_000, 10_000, 100_000)}
DATA = [
    ("linear", "Diabetes patients", diabetes.data, diabetes.target),
    ("linear", "Made-up", small[0], small[1]),
    ("linear", "Made-up", medium[0], medium[1]),
    ("linear", "Made-up", large[0], large[1]),
    ("logistic", "Iris flowers", iris.data[50:], iris.target[50:] - 1.0),
    ("logistic", "Tumors", cancer.data[:, :10], cancer.target.astype(float)),
    ("logistic", "Made-up", small[0], small[2]),
    ("logistic", "Made-up", medium[0], medium[2]),
    ("logistic", "Made-up", large[0], large[2]),
    # The number is the degree of the curve.
    ("polynomial 3", "Made-up", *curves[1_000]),
    ("polynomial 3", "Made-up", *curves[10_000]),
    ("polynomial 3", "Made-up", *curves[100_000]),
    ("polynomial 10", "Made-up", *curves[100_000]),
    ("multiclass", "Iris flowers", iris.data, iris.target.astype(float)),
    ("multiclass", "Wines", wine.data, wine.target.astype(float)),
    ("multiclass", "Handwritten digits", pixels, digits.target.astype(float)),
    ("multiclass", "Made-up", *made_up_groups(100_000, 5, 10)),
]


def ours(kind, x, y, folder):
    """Trains with ml-regression, in the program of this folder."""
    path = Path(folder) / "data.bin"
    np.column_stack([x, y]).astype("<f8").tofile(path)
    command = ["cargo", "run", "-q", "--release", "-p", "comparison", "--"]
    command += [kind, str(path), str(x.shape[1]), str(RUNS)]
    result = json.loads(subprocess.check_output(command))
    return result["milliseconds"], np.array(result["thetas"])


def theirs(kind, x, y):
    if kind == "linear":
        model = LinearRegression()
    elif kind.startswith("polynomial"):
        degree = int(kind.split()[1])
        # Scaled from -1 to 1, as ml-regression does. Without this, the high powers are so
        # large that scikit-learn finds a much worse curve.
        powers = PolynomialFeatures(degree, include_bias=False)
        model = make_pipeline(MinMaxScaler((-1, 1)), powers, LinearRegression())
    elif kind == "multiclass":
        # The same regularization as ml-regression, 0.01 for each row.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1 / (0.01 * len(y))))
    else:
        # Without a penalty, because ml-regression has none. The inputs are scaled,
        # as ml-regression does, and the other settings are the default ones.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf))
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        model.fit(x, y)
        times.append(time.perf_counter() - start)
    return min(times) * 1000, model


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    print(f"scikit-learn {sklearn.__version__}, fastest of {RUNS} runs\n")
    print("| Model | Data | Rows | Inputs | ml-regression | scikit-learn | Loss of ml-regression | Loss of scikit-learn |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    with tempfile.TemporaryDirectory() as folder:
        for kind, name, x, y in DATA:
            our_time, thetas = ours(kind, x, y, folder)
            their_time, model = theirs(kind, x, y)
            if kind.startswith("polynomial"):
                center, scale, *thetas = thetas
                values = np.polynomial.polynomial.polyval((x[:, 0] - center) / scale, thetas)
            elif kind == "multiclass":
                thetas = thetas.reshape(-1, x.shape[1] + 1)
                values = thetas[:, 0] + x @ thetas[:, 1:].T
            else:
                values = thetas[0] + x @ thetas[1:]
            if kind == "multiclass":
                chances = np.exp(values - values.max(1, keepdims=True))
                chances /= chances.sum(1, keepdims=True)
                losses = log_loss(y, chances), log_loss(y, model.predict_proba(x))
            elif kind != "logistic":
                losses = mean_squared_error(y, values), mean_squared_error(y, model.predict(x))
            else:
                losses = log_loss(y, 1 / (1 + np.exp(-values))), log_loss(y, model.predict_proba(x))
            print(f"| {kind} | {name} | {len(y):,} | {x.shape[1]} | {our_time:.2f} ms | {their_time:.2f} ms "
                  f"| {losses[0]:.6g} | {losses[1]:.6g} |")


if __name__ == "__main__":
    sys.exit(main())
