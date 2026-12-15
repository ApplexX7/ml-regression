use car_price::{dataset_path, load_model, read_dataset};
use ml_regression::Plot;
use std::{fs, process};

const PLOT_FILE: &str = "plot.svg";

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let (mileages, prices) = read_dataset(&dataset_path())?;
    let model = load_model()?;
    if model.is_none() {
        println!("The model is not trained: only the cars are drawn");
    }

    let svg = Plot::new()
        .title("Car price by mileage")
        .x_label("Mileage (km)")
        .y_label("Price")
        .to_svg(&mileages, &prices, model.as_ref())
        .map_err(|e| e.to_string())?;
    fs::write(PLOT_FILE, svg).map_err(|e| format!("cannot write {PLOT_FILE}: {e}"))?;
    println!("Saved to {PLOT_FILE}");
    Ok(())
}
