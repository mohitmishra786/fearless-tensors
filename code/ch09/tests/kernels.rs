//! All kernels against the definition of the product.

use ch09::arrays::Tile;
use ch09::cpus::{self, L};
use tensor::Cpu;

const DEPTH: usize = 7;

/// Whole numbers, so that all orders of the sum give the same result
fn panel(len: usize) -> Vec<f32> {
    (0..len).map(|n| (n * 7 % 11) as f32 - 5.0).collect()
}

type Kernel<const V: usize, const R: usize> =
    fn(Cpu, &[f32], &[f32]) -> Option<Tile<L, V, R>>;

fn check<const V: usize, const R: usize>(f: Kernel<V, R>) {
    let (a, b) = (panel(DEPTH * R), panel(DEPTH * V * L));
    let Some(tile) = f(Cpu::detect(), &a, &b) else { return };
    for (r, row) in tile.iter().enumerate() {
        for (c, x) in row.as_flattened().iter().enumerate() {
            let sum: f32 = (0..DEPTH)
                .map(|p| a[p * R + r] * b[p * V * L + c])
                .sum();
            assert_eq!(*x, sum, "row {r}, column {c}");
        }
    }
}

#[test]
fn all_versions() {
    check(cpus::tile::<1, 4>);
    check(cpus::tile::<2, 6>);
    check(cpus::tile::<3, 8>);
    check(cpus::intrinsics::<2, 6>);
    check(cpus::intrinsics::<3, 8>);
    check(cpus::w4x1);
    check(cpus::w4x2);
    check(cpus::w6x2);
    check(cpus::w8x2);
    check(cpus::w4x3);
    check(cpus::w8x3);
}

#[test]
fn flat() {
    let (a, b) = (panel(DEPTH * 6), panel(DEPTH * 2 * L));
    let cpu = Cpu::detect();
    let flat = cpus::flat::<{ 2 * L }, 6>(cpu, &a, &b);
    let tile = cpus::tile::<2, 6>(cpu, &a, &b);
    if let (Some(flat), Some(tile)) = (flat, tile) {
        assert_eq!(
            flat.as_flattened(),
            tile.as_flattened().as_flattened()
        );
    }
}
