//! Matrices of 8-bit numbers with a scale for each row.
#![forbid(unsafe_code)]

use crate::model::Rows;
use crate::packed::grow;
use crate::transformer::{Matrix, fits};
use crate::{Bytes, Cpu, Tensor, TensorError, View, ViewMut};
use std::ops::Range;

// ANCHOR: row
/// A row of small integers and the scale that belongs to them. Element
/// `i` is `numbers[i] * scale`. No number is -128.
#[derive(Clone, Copy, Debug)]
pub struct QuantRow<'a> {
    numbers: &'a [i8],
    scale: f32,
}

impl<'a> QuantRow<'a> {
    /// Put the two together. The numbers must be between -127 and 127.
    pub fn new(
        numbers: &'a [i8],
        scale: f32,
    ) -> Result<QuantRow<'a>, TensorError> {
        if numbers.contains(&i8::MIN) {
            return Err(TensorError::OutOfRange);
        }
        Ok(QuantRow { numbers, scale })
    }

    /// The integers
    pub fn numbers(self) -> &'a [i8] {
        self.numbers
    }

    /// What one step of the integers is worth
    pub fn scale(self) -> f32 {
        self.scale
    }
}
// ANCHOR_END: row

// ANCHOR: quantize
/// Adding 1.5 * 2^23 rounds, as in chapter 12.
const SHIFT: f32 = 12_582_912.0;

impl Cpu {
    /// Write the closest integers to `to`, and return their scale. The
    /// largest element becomes 127 or -127.
    pub fn quantize(
        self,
        x: &[f32],
        to: &mut [i8],
    ) -> Result<f32, TensorError> {
        let (expected, found) = (x.len(), to.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        self.run(|| {
            let largest = largest_size(x)?;
            let scale = largest / 127.0;
            let steps = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (to, x) in to.iter_mut().zip(x) {
                let n = (x * steps).clamp(-127.0, 127.0);
                *to = (n + SHIFT).to_bits() as i8;
            }
            Ok(scale)
        })
    }
}
// ANCHOR_END: quantize

/// The largest distance from 0, if all elements are finite
#[inline(always)]
fn largest_size(x: &[f32]) -> Result<f32, TensorError> {
    // The bits of numbers without a sign have the order of the numbers.
    let bits = x.iter().map(|x| x.to_bits() & 0x7fff_ffff);
    let largest = f32::from_bits(bits.fold(0, u32::max));
    if largest.is_finite() {
        Ok(largest)
    } else {
        Err(TensorError::NotFinite)
    }
}

// ANCHOR: matrix
/// A matrix of 8-bit integers. Each row has its own scale.
pub struct Quantized {
    numbers: Tensor<i8>,
    scales: Vec<f32>,
}

impl Quantized {
    /// The closest matrix of this type.
    pub fn new(v: View<'_, f32>) -> Result<Quantized, TensorError> {
        let &[rows, columns] = v.shape() else {
            return Err(TensorError::Dimensions(v.shape().len()));
        };
        let mut numbers = Tensor::zeros(&[rows, columns])?;
        let mut scales = Vec::new();
        grow(&mut scales, rows)?;
        let cpu = Cpu::detect();
        let mut to = numbers.view_mut();
        for (i, scale) in scales.iter_mut().enumerate() {
            *scale = cpu.quantize(v.row(&[i])?, to.row_mut(&[i])?)?;
        }
        Ok(Quantized { numbers, scales })
    }
    // ANCHOR_END: matrix

    /// The sizes of the two dimensions
    pub fn shape(&self) -> &[usize] {
        self.numbers.shape()
    }

    /// Row `i` with its scale
    pub fn row(&self, i: usize) -> Result<QuantRow<'_>, TensorError> {
        let numbers = self.numbers.view().row(&[i])?;
        Ok(QuantRow { numbers, scale: self.scales[i] })
    }

    // ANCHOR: times
    /// Write the product with a vector to `y`.
    pub fn times(
        &self,
        x: QuantRow<'_>,
        y: &mut [f32],
    ) -> Result<(), TensorError> {
        let (expected, found) = (self.scales.len(), y.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        let bytes = Bytes::detect();
        for (i, y) in y.iter_mut().enumerate() {
            *y = bytes.dot(self.row(i)?, x)?;
        }
        Ok(())
    }
    // ANCHOR_END: times

    /// All rows, for a function that wants a `Matrix`
    pub fn view(&self) -> QuantView<'_> {
        QuantView { all: self, rows: (0, self.scales.len()) }
    }
}

// ANCHOR: quant_type
/// Some rows of a matrix with 8-bit numbers
#[derive(Clone, Copy)]
pub struct QuantView<'a> {
    all: &'a Quantized,
    /// The first row, and the one after the last
    rows: (usize, usize),
}
// ANCHOR_END: quant_type

impl Matrix for QuantView<'_> {
    fn rows(self) -> usize {
        self.rows.1 - self.rows.0
    }

    // ANCHOR: quant_view
    fn times(
        self,
        cpu: Cpu,
        x: View<'_, f32>,
        mut to: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let words = fits(self.rows(), &x, &to)?;
        let bytes = Bytes::detect();
        let mut numbers = vec![0; self.all.shape()[1]];
        for n in 0..words {
            let scale = cpu.quantize(x.row(&[n])?, &mut numbers)?;
            let x = QuantRow { numbers: &numbers, scale };
            let to = to.row_mut(&[n])?;
            for (i, to) in (self.rows.0..self.rows.1).zip(to) {
                *to = bytes.dot(self.all.row(i)?, x)?;
            }
        }
        Ok(())
    }
    // ANCHOR_END: quant_view
}

impl Rows for QuantView<'_> {
    fn part(self, rows: Range<usize>) -> Result<Self, TensorError> {
        if rows.start > rows.end || rows.end > self.rows() {
            return Err(TensorError::OutOfRange);
        }
        let first = self.rows.0;
        let rows = (first + rows.start, first + rows.end);
        Ok(QuantView { rows, ..self })
    }

    fn copy_row(
        self,
        i: usize,
        to: &mut [f32],
    ) -> Result<(), TensorError> {
        if i >= self.rows() {
            return Err(TensorError::OutOfRange);
        }
        let row = self.all.row(self.rows.0 + i)?;
        let (expected, found) = (row.numbers.len(), to.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        for (to, &n) in to.iter_mut().zip(row.numbers) {
            *to = f32::from(n) * row.scale;
        }
        Ok(())
    }
}
