use ft_linear_regression::Trainer;
use std::{env, fs, process};

const DEFAULT_DATASET: &str = "data.csv";
const THETA_FILE: &str = "theta.csv";
const LEARNING_RATE: f64 = 0.1;
const ITERATIONS: usize = 10_000;

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_DATASET.to_string());
    let (mileages, prices) = read_dataset(&path)?;
    let model = Trainer::new()
        .learning_rate(LEARNING_RATE)
        .iterations(ITERATIONS)
        .fit(&mileages, &prices)
        .map_err(|e| e.to_string())?;

    fs::write(THETA_FILE, format!("{},{}\n", model.theta0, model.theta1))
        .map_err(|e| format!("cannot write {THETA_FILE}: {e}"))?;

    println!("Trained on {} cars from {path}", mileages.len());
    println!("theta0 = {}", model.theta0);
    println!("theta1 = {}", model.theta1);
    println!("Saved to {THETA_FILE}");
    Ok(())
}

/// Reads a `km,price` CSV file. The first line is the header.
fn read_dataset(path: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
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
