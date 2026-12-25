//! The kernels for AVX-512 against plain loops. With NEED=avx512 it is
//! an error if the processor does not have it.
#![forbid(unsafe_code)]

use app_b::{Avx512, tile_before};
use tensor::Cpu;
use tensor::testing::Rng;

/// Small whole numbers, so that every order gives the same sum
fn numbers(n: usize, rng: &mut Rng) -> Vec<f32> {
    let x = rng.tensor(&[n]).unwrap();
    x.as_slice().iter().map(|x| (x * 8.0).round()).collect()
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn wide() -> Option<Avx512> {
    let found = Avx512::detect();
    let need = std::env::var("NEED").unwrap_or_default();
    assert!(found.is_some() || !need.contains("avx512"));
    found
}

#[test]
fn dots_of_all_short_lengths() {
    let Some(wide) = wide() else { return };
    let mut rng = Rng::new(1);
    for n in 0..200 {
        let (x, y) = (numbers(n, &mut rng), numbers(n, &mut rng));
        assert_eq!(wide.dot(&x, &y), dot(&x, &y), "{n}");
        assert_eq!(wide.dot_mask(&x, &y), dot(&x, &y), "{n} masked");
    }
}

fn check<const MR: usize, const NR: usize>(
    f: impl Fn(&[f32], &[f32]) -> [[f32; NR]; MR],
) {
    let mut rng = Rng::new(2);
    let depth = 5;
    let a = numbers(MR * depth, &mut rng);
    let b = numbers(NR * depth, &mut rng);
    let tile = f(&a, &b);
    for (i, row) in tile.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            let products =
                (0..depth).map(|p| a[MR * p + i] * b[NR * p + j]);
            assert_eq!(c, products.sum::<f32>(), "{i} {j}");
        }
    }
}

fn flat(row: [[f32; 16]; 2]) -> [f32; 32] {
    std::array::from_fn(|j| row[j / 16][j % 16])
}

#[test]
fn tiles() {
    check(|a, b| tile_before(Cpu::detect(), a, b));
    if let Some(wide) = wide() {
        check::<6, 32>(|a, b| wide.tile(a, b));
        check::<14, 32>(|a, b| wide.tile(a, b));
        check(|a, b| wide.registers::<14>(a, b).map(flat));
        check(|a, b| wide.intrinsics::<14>(a, b).map(flat));
    }
}
