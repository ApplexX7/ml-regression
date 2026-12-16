use car_price::{dataset_path, load_model, read_dataset};
use ml_regression::Loss;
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
    let rmse = model
        .loss(Loss::Rmse, &mileages, &prices)
        .map_err(|e| e.to_string())?;

    println!("Precision on {} cars from {path}", mileages.len());
    println!("R² score:      {r_squared:.4} (1 is a perfect fit)");
    println!("RMSE:          {rmse:.2} (typical error, in the unit of the price)");
    Ok(())
}
