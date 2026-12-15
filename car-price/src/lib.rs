//! Code shared by the car price programs: the dataset and the theta file.

use ml_regression::{FileError, Model, read_csv};
use std::env;
use std::io::ErrorKind;

const DEFAULT_DATASET: &str = "data.csv";

/// Where `train` saves the thetas for the other programs.
pub const THETA_FILE: &str = "theta.csv";

/// The dataset given as first argument, or `data.csv`.
pub fn dataset_path() -> String {
    env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_DATASET.to_string())
}

/// Reads the mileages and the prices.
pub fn read_dataset(path: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    read_csv(path, "km", "price").map_err(|e| format!("cannot read {path}: {e}"))
}

/// Loads the trained thetas, or `None` if the training was never run.
pub fn load_model() -> Result<Option<Model>, String> {
    match Model::load(THETA_FILE) {
        Ok(model) => Ok(Some(model)),
        Err(FileError::Io(e)) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {THETA_FILE}: {e}")),
    }
}
