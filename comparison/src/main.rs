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

    let trainer = Trainer::new();
    let mut thetas = Vec::new();
    let mut fastest = f64::INFINITY;
    for _ in 0..runs {
        let start = Instant::now();
        let (theta0, others) = if kind == "linear" {
            let model = trainer.fit_multi(&x, &y)?;
            (model.theta0, model.thetas)
        } else {
            let model = trainer.fit_logistic(&x, &y)?;
            (model.theta0, model.thetas)
        };
        fastest = fastest.min(start.elapsed().as_secs_f64() * 1000.0);
        thetas = [vec![theta0], others].concat();
    }
    println!("{{\"milliseconds\": {fastest}, \"thetas\": {thetas:?}}}");
    Ok(())
}
