//! Products on several threads, in the order of chapter 10.
#![forbid(unsafe_code)]

use rayon::iter::{ParallelBridge, ParallelIterator};
use std::sync::{Mutex, PoisonError};
use std::thread;
use tensor::{Packed, TensorError, View, ViewMut};

// ANCHOR: scoped
/// c += a * b. Each thread gets some rows of `c`, and does everything
/// else for itself.
pub fn scoped(
    packed: &mut [Packed],
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let rows = c.shape()[0].div_ceil(packed.len());
    thread::scope(|s| {
        let parts = c.parts(0, rows).enumerate().zip(packed);
        let threads: Vec<_> = parts
            .map(|((n, c), packed)| {
                s.spawn(move || own_rows(packed, n * rows, a, b, c))
            })
            .collect();
        threads.into_iter().try_for_each(|t| t.join().unwrap())
    })
}
// ANCHOR_END: scoped

// ANCHOR: own_rows
/// The product for the rows of `a` from `first` on
fn own_rows(
    packed: &mut Packed,
    first: usize,
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let a = a.slice(0, first..first + c.shape()[0])?;
    packed.matmul(a, b, c)
}
// ANCHOR_END: own_rows

// ANCHOR: rayon
/// The same with the threads of Rayon.
pub fn with_rayon(
    packed: &[Mutex<Packed>],
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let rows = c.shape()[0].div_ceil(packed.len());
    let parts = c.parts(0, rows).enumerate().zip(packed);
    parts.par_bridge().try_for_each(|((n, c), packed)| {
        let mut packed =
            packed.lock().unwrap_or_else(PoisonError::into_inner);
        own_rows(&mut packed, n * rows, a, b, c)
    })
}
// ANCHOR_END: rayon

/// The number of threads that the system offers
pub fn available() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}
