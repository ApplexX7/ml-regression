use car_price::load_model;
use std::io::{self, Write};
use std::process;

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    // Without training, the default model has both thetas set to 0.
    let model = load_model()?.unwrap_or_default();
    let mileage = ask_mileage()?;
    println!("Estimated price: {:.2}", model.estimate(mileage));
    Ok(())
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
