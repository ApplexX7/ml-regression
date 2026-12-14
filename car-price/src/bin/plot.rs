use car_price::{dataset_path, load_model, read_dataset};
use plotters::prelude::*;
use std::error::Error;
use std::process;

const PLOT_FILE: &str = "plot.svg";
const CARS_COLOR: RGBColor = RGBColor(37, 125, 224);
const LINE_COLOR: RGBColor = RGBColor(244, 114, 48);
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
    let model = load_model()?;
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

    if let Some(model) = model {
        let min_mileage = mileages.iter().copied().fold(f64::INFINITY, f64::min);
        let line = [min_mileage, max_mileage].map(|km| (km, model.estimate(km)));
        chart
            .draw_series([PathElement::new(line, LINE_COLOR.stroke_width(2))])?
            .label("Regression line")
            .legend(|(x, y)| PathElement::new([(x, y), (x + 20, y)], LINE_COLOR.stroke_width(2)));
        // Draws nothing more: it only adds the points to the legend.
        chart
            .draw_series(std::iter::empty::<Circle<(f64, f64), i32>>())?
            .label("Cars")
            .legend(|(x, y)| Circle::new((x + 10, y), 5, CARS_COLOR.filled()));
        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .label_font(("sans-serif", 14, &TEXT_COLOR))
            .background_style(WHITE)
            .draw()?;
    } else {
        println!("The model is not trained: only the cars are drawn");
    }

    root.present()?;
    println!("Saved to {PLOT_FILE}");
    Ok(())
}

fn max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}
