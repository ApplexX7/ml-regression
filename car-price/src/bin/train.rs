use car_price::{THETA_FILE, dataset_path, read_dataset};
use simple_linreg::Trainer;
use std::process;

const LEARNING_RATE: f64 = 0.1;
const ITERATIONS: usize = 10_000;

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let path = dataset_path();
    let (mileages, prices) = read_dataset(&path)?;
    let model = Trainer::new()
        .learning_rate(LEARNING_RATE)
        .iterations(ITERATIONS)
        .fit(&mileages, &prices)
        .map_err(|e| e.to_string())?;
    model
        .save(THETA_FILE)
        .map_err(|e| format!("cannot write {THETA_FILE}: {e}"))?;

    println!("Trained on {} cars from {path}", mileages.len());
    println!("theta0 = {}", model.theta0);
    println!("theta1 = {}", model.theta1);
    println!("Saved to {THETA_FILE}");
    Ok(())
}
