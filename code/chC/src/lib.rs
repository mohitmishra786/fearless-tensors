//! Appendix C. Training a small network, with gradients by hand and
//! with a tape.
#![forbid(unsafe_code)]

pub mod tape;

use tensor::functions::exp;
use tensor::testing::Rng;
use tensor::{Tensor, TensorError, View, matmul_packed, update};

/// A matrix of `f32`
pub type T = Tensor<f32>;

// ANCHOR: weights
/// W, b, V and c of the network tanh(x W + b) V + c
pub type Weights = [T; 4];
// ANCHOR_END: weights

/// a * b in a new tensor
pub fn product(
    a: View<'_, f32>,
    b: View<'_, f32>,
) -> Result<T, TensorError> {
    let (&[rows, _], &[_, columns]) = (a.shape(), b.shape()) else {
        return Err(TensorError::Dimensions(a.shape().len()));
    };
    let mut c = Tensor::zeros(&[rows, columns])?;
    matmul_packed(a, b, c.view_mut())?;
    Ok(c)
}

// ANCHOR: sum_rows
/// The sum of all rows, as a matrix with one row
pub fn sum_rows(x: &T) -> Result<T, TensorError> {
    let &[rows, columns] = x.shape() else {
        return Err(TensorError::Dimensions(x.shape().len()));
    };
    let mut sum = Tensor::zeros(&[1, columns])?;
    for i in 0..rows {
        let row = x.view().slice(0, i..i + 1)?;
        update(sum.view_mut(), row, |sum, x| sum + x)?;
    }
    Ok(sum)
}
// ANCHOR_END: sum_rows

/// With `exp` of the library, so that each processor gets the same bits
pub fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (1.0 + exp(2.0 * x))
}

// ANCHOR: forward
/// The hidden numbers and the answers, for points in the rows of `x`
pub fn forward(
    weights: &Weights,
    x: &T,
) -> Result<(T, T), TensorError> {
    let [w, b, v, c] = weights;
    let mut h = product(x.view(), w.view())?;
    update(h.view_mut(), b.view(), |h, b| tanh(h + b))?;
    let mut y = product(h.view(), v.view())?;
    update(y.view_mut(), c.view(), |y, c| y + c)?;
    Ok((h, y))
}

/// The mean of the squared errors
pub fn loss(y: &T, want: &T) -> f32 {
    let pairs = y.as_slice().iter().zip(want.as_slice());
    let sum: f32 = pairs.map(|(y, want)| (y - want).powi(2)).sum();
    sum / want.as_slice().len() as f32
}
// ANCHOR_END: forward

// ANCHOR: gradient
/// How the loss changes with each weight
pub fn gradient(
    weights: &Weights,
    x: &T,
    want: &T,
) -> Result<Weights, TensorError> {
    let (h, mut dy) = forward(weights, x)?;
    let scale = 2.0 / want.as_slice().len() as f32;
    update(dy.view_mut(), want.view(), |y, want| scale * (y - want))?;

    let v = weights[2].view();
    let dv = product(h.view().transpose(0, 1)?, dy.view())?;
    let dc = sum_rows(&dy)?;

    let mut dh = product(dy.view(), v.transpose(0, 1)?)?;
    update(dh.view_mut(), h.view(), |d, h| d * (1.0 - h * h))?;
    let dw = product(x.view().transpose(0, 1)?, dh.view())?;
    let db = sum_rows(&dh)?;
    Ok([dw, db, dv, dc])
}
// ANCHOR_END: gradient

// ANCHOR: numerical
/// The same, by moving one weight at a time by `step`
pub fn numerical(
    weights: &Weights,
    x: &T,
    want: &T,
    step: f32,
) -> Result<Weights, TensorError> {
    let mut moved = weights.clone();
    let mut slopes = weights.clone();
    for k in 0..weights.len() {
        for (i, &old) in weights[k].as_slice().iter().enumerate() {
            let mut at = |value| {
                moved[k].as_mut_slice()[i] = value;
                Ok(loss(&forward(&moved, x)?.1, want))
            };
            let rise = at(old + step)? - at(old - step)?;
            at(old)?;
            slopes[k].as_mut_slice()[i] = rise / (2.0 * step);
        }
    }
    Ok(slopes)
}
// ANCHOR_END: numerical

/// The size of a - b as a part of the size of b
pub fn difference(a: &Weights, b: &Weights) -> f64 {
    let (mut wrong, mut all) = (0.0, 0.0);
    for (a, b) in a.iter().zip(b) {
        for (&a, &b) in a.as_slice().iter().zip(b.as_slice()) {
            wrong += (f64::from(a) - f64::from(b)).powi(2);
            all += f64::from(b).powi(2);
        }
    }
    (wrong / all).sqrt()
}

// ANCHOR: points
/// Points in a square, and a 1 for each one inside of a circle
pub fn points(
    count: usize,
    rng: &mut Rng,
) -> Result<(T, T), TensorError> {
    let x = rng.tensor(&[count, 2])?;
    let want = Tensor::from_fn(&[count, 1], |n| {
        let (a, b) = (x[[n, 0]], x[[n, 1]]);
        if a * a + b * b < 0.5 { 1.0 } else { 0.0 }
    })?;
    Ok((x, want))
}
// ANCHOR_END: points

/// A network that knows nothing yet
pub fn start(
    hidden: usize,
    rng: &mut Rng,
) -> Result<Weights, TensorError> {
    let shapes = [[2, hidden], [1, hidden], [hidden, 1], [1, 1]];
    let [w, b, v, c] = shapes.map(|shape| rng.tensor(&shape));
    Ok([w?, b?, v?, c?])
}

/// The answers for the whole square: `#` for more than a half
pub fn picture(weights: &Weights) -> Result<String, TensorError> {
    const ROWS: usize = 13;
    const COLUMNS: usize = 26;
    let place = |i: usize, n: usize| {
        (2 * i + 1) as f32 / n as f32 - 1.0 // the middle of a cell
    };
    let x = Tensor::from_fn(&[ROWS * COLUMNS, 2], |n| {
        let (row, column) = (n / 2 / COLUMNS, n / 2 % COLUMNS);
        [place(column, COLUMNS), place(row, ROWS)][n % 2]
    })?;
    let (_, y) = forward(weights, &x)?;
    let mut text = String::new();
    for row in y.as_slice().chunks(COLUMNS) {
        text.extend(
            row.iter().map(|&y| if y > 0.5 { '#' } else { '.' }),
        );
        text.push('\n');
    }
    Ok(text)
}
