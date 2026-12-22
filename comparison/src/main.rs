//! Trains one model on the data of `compare.py`, and prints the thetas and the time.

use ml_regression::Trainer;
use std::time::Instant;
use std::{env, error, fs};

fn main() -> Result<(), Box<dyn error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [kind, path, inputs, runs] = args.as_slice() else {
        return Err("this program is started by compare.py".into());
    };
    let (inputs, runs): (usize, usize) = (inputs.parse()?, runs.parse()?);

    // Each row has the inputs, then y.
    let numbers: Vec<f64> = fs::read(path)?
        .as_chunks()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect();
    let rows = numbers.chunks_exact(inputs + 1);
    let x: Vec<&[f64]> = rows.clone().map(|row| &row[..inputs]).collect();
    let y: Vec<f64> = rows.map(|row| row[inputs]).collect();

    // The degree of a curve comes after its name, such as "polynomial 3".
    let degree = kind
        .strip_prefix("polynomial ")
        .map(str::parse)
        .transpose()?;
    let first: Vec<f64> = x.iter().map(|row| row[0]).collect();

    let trainer = Trainer::new();
    let mut thetas = Vec::new();
    let mut fastest = f64::INFINITY;
    for _ in 0..runs {
        let start = Instant::now();
        let found = if let Some(degree) = degree {
            let model = trainer.fit_polynomial(&first, &y, degree)?;
            vec![vec![model.center, model.scale, model.theta0], model.thetas]
        } else if kind == "multiclass" {
            // Without regularization, some of these datasets have no best model.
            let groups: Vec<u32> = y.iter().map(|&group| group as u32).collect();
            let model = trainer.regularization(0.01).fit_multiclass(&x, &groups)?;
            let each = model.theta0s.iter().zip(model.thetas);
            each.map(|(theta0, thetas)| [vec![*theta0], thetas].concat())
                .collect()
        } else if kind == "linear" {
            let model = trainer.fit_multi(&x, &y)?;
            vec![vec![model.theta0], model.thetas]
        } else {
            let model = trainer.fit_logistic(&x, &y)?;
            vec![vec![model.theta0], model.thetas]
        };
        fastest = fastest.min(start.elapsed().as_secs_f64() * 1000.0);
        thetas = found.concat();
    }
    println!("{{\"milliseconds\": {fastest}, \"thetas\": {thetas:?}}}");
    Ok(())
}
