use car_price::{dataset_path, load_model, read_dataset};
use std::process;

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let model = load_model()?.ok_or("the model is not trained, run the training program first")?;
    let path = dataset_path();
    let (mileages, prices) = read_dataset(&path)?;

    let r_squared = model
        .r_squared(&mileages, &prices)
        .map_err(|e| e.to_string())?;
    let mse = model
        .mean_squared_error(&mileages, &prices)
        .map_err(|e| e.to_string())?;

    println!("Precision on {} cars from {path}", mileages.len());
    println!("R² score:      {r_squared:.4} (1 is a perfect fit)");
    // The square root brings the error back to the unit of the price.
    println!("Typical error: {:.2} (in price)", mse.sqrt());
    Ok(())
}
