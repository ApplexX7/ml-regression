//! Calculations on long lists of numbers, written so that the processor can work on
//! several numbers at once.

const LANES: usize = 8;

/// The sum of `a[i] * b[i]`.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0; LANES];
    let (a_groups, a_rest) = a.as_chunks::<LANES>();
    let (b_groups, b_rest) = b.as_chunks::<LANES>();
    for (a, b) in a_groups.iter().zip(b_groups) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_uses_every_number() {
        for len in [0, 1, 7, 8, 9, 16, 35] {
            let a: Vec<f64> = (0..len).map(f64::from).collect();
            let b: Vec<f64> = a.iter().map(|v| v + 1.0).collect();
            let expected: f64 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
            assert_eq!(dot(&a, &b), expected, "{len}");
        }
    }
}
