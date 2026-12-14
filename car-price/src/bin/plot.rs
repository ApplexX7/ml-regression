use car_price::{dataset_path, read_dataset};
use plotters::prelude::*;
use std::error::Error;
use std::process;

const PLOT_FILE: &str = "plot.svg";
const CARS_COLOR: RGBColor = RGBColor(37, 125, 224);
const TITLE_COLOR: RGBColor = RGBColor(25, 25, 25);
const TEXT_COLOR: RGBColor = RGBColor(102, 102, 102);
const GRID_COLOR: RGBColor = RGBColor(230, 230, 230);

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let (mileages, prices) = read_dataset(&dataset_path())?;
    if mileages.is_empty() {
        return Err("the dataset is empty".into());
    }
    let max_mileage = max(&mileages);
    let max_price = max(&prices);

    let root = SVGBackend::new(PLOT_FILE, (900, 600)).into_drawing_area();
    root.fill(&WHITE)?;

    // The axes start at 0, with some space after the highest values.
    let mut chart = ChartBuilder::on(&root)
        .caption("Car price by mileage", ("sans-serif", 24, &TITLE_COLOR))
        .margin(20)
        .x_label_area_size(50)
        .y_label_area_size(70)
        .build_cartesian_2d(0.0..max_mileage * 1.05, 0.0..max_price * 1.1)?;

    chart
        .configure_mesh()
        .x_desc("Mileage (km)")
        .y_desc("Price")
        .x_label_formatter(&|v| format!("{v:.0}"))
        .y_label_formatter(&|v| format!("{v:.0}"))
        .label_style(("sans-serif", 14, &TEXT_COLOR))
        .axis_style(GRID_COLOR)
        .bold_line_style(GRID_COLOR)
        .light_line_style(TRANSPARENT)
        .draw()?;

    // A white ring keeps overlapping points readable.
    for (radius, color) in [(7, WHITE), (5, CARS_COLOR)] {
        let points = mileages.iter().zip(&prices);
        chart.draw_series(
            points.map(|(&km, &price)| Circle::new((km, price), radius, color.filled())),
        )?;
    }

    root.present()?;
    println!("Saved to {PLOT_FILE}");
    Ok(())
}

fn max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}
