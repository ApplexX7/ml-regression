use ft_linear_regression::Model;
use std::io::{self, ErrorKind, Write};
use std::{fs, process};

const THETA_FILE: &str = "theta.csv";

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let model = load_model()?;
    let mileage = ask_mileage()?;
    println!("Estimated price: {:.2}", model.estimate(mileage));
    Ok(())
}

/// Loads the trained thetas, or 0 and 0 if the training was never run.
fn load_model() -> Result<Model, String> {
    let content = match fs::read_to_string(THETA_FILE) {
        Ok(content) => content,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Model::default()),
        Err(e) => return Err(format!("cannot read {THETA_FILE}: {e}")),
    };
    parse_model(&content)
        .ok_or_else(|| format!("{THETA_FILE} is invalid, run the training program again"))
}

fn parse_model(content: &str) -> Option<Model> {
    let (theta0, theta1) = content.trim().split_once(',')?;
    let theta0: f64 = theta0.parse().ok()?;
    let theta1: f64 = theta1.parse().ok()?;
    (theta0.is_finite() && theta1.is_finite()).then_some(Model { theta0, theta1 })
}

fn ask_mileage() -> Result<f64, String> {
    print!("Enter a mileage (km): ");
    io::stdout().flush().map_err(|e| e.to_string())?;

    let mut input = String::new();
    io::stdin()
        .read_line(&mut input)
        .map_err(|e| e.to_string())?;
    match input.trim().parse::<f64>() {
        Ok(km) if km.is_finite() && km >= 0.0 => Ok(km),
        _ => Err("the mileage must be a number, 0 or greater".to_string()),
    }
}
