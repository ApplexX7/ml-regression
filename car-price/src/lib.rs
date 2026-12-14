//! Code shared by the car price programs: the dataset and the theta file.

use simple_linreg::Model;
use std::io::ErrorKind;
use std::{env, fs};

const DEFAULT_DATASET: &str = "data.csv";

/// Where `train` saves the thetas for the other programs.
pub const THETA_FILE: &str = "theta.csv";

/// The dataset given as first argument, or `data.csv`.
pub fn dataset_path() -> String {
    env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_DATASET.to_string())
}

/// Reads a `km,price` CSV file. The first line is the header.
pub fn read_dataset(path: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    let content = fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut mileages = Vec::new();
    let mut prices = Vec::new();

    for (i, line) in content.lines().enumerate().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let (km, price) = parse_row(line)
            .ok_or_else(|| format!("{path}, line {}: expected 'km,price', got '{line}'", i + 1))?;
        mileages.push(km);
        prices.push(price);
    }
    Ok((mileages, prices))
}

fn parse_row(line: &str) -> Option<(f64, f64)> {
    let (km, price) = line.split_once(',')?;
    let km: f64 = km.trim().parse().ok()?;
    let price: f64 = price.trim().parse().ok()?;
    (km.is_finite() && price.is_finite()).then_some((km, price))
}

/// Saves the trained thetas.
pub fn save_model(model: &Model) -> Result<(), String> {
    fs::write(THETA_FILE, format!("{},{}\n", model.theta0, model.theta1))
        .map_err(|e| format!("cannot write {THETA_FILE}: {e}"))
}

/// Loads the trained thetas, or `None` if the training was never run.
pub fn load_model() -> Result<Option<Model>, String> {
    let content = match fs::read_to_string(THETA_FILE) {
        Ok(content) => content,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read {THETA_FILE}: {e}")),
    };
    parse_model(&content)
        .map(Some)
        .ok_or_else(|| format!("{THETA_FILE} is invalid, run the training program again"))
}

fn parse_model(content: &str) -> Option<Model> {
    let (theta0, theta1) = content.trim().split_once(',')?;
    let theta0: f64 = theta0.parse().ok()?;
    let theta1: f64 = theta1.parse().ok()?;
    (theta0.is_finite() && theta1.is_finite()).then_some(Model { theta0, theta1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dataset_rows() {
        assert_eq!(parse_row("240000,3650"), Some((240000.0, 3650.0)));
        for bad in ["", "240000", "a,b", "1,2,3", "nan,1"] {
            assert_eq!(parse_row(bad), None, "{bad}");
        }
    }

    #[test]
    fn parses_saved_thetas() {
        let model = Model {
            theta0: 8499.5,
            theta1: -0.02,
        };
        assert_eq!(parse_model("8499.5,-0.02\n"), Some(model));
        for bad in ["", "8499.5", "a,b", "inf,1"] {
            assert_eq!(parse_model(bad), None, "{bad}");
        }
    }
}
