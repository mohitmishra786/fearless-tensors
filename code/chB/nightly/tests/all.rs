//! Each kernel against plain loops
#![forbid(unsafe_code)]

use app_b::Avx512;
use nightly::{needed, portable};
use tensor::Cpu;
use tensor::testing::Rng;

/// Small whole numbers, so that every order gives the same sum
fn numbers(n: usize, rng: &mut Rng) -> Vec<f32> {
    let x = rng.tensor(&[n]).unwrap();
    x.as_slice().iter().map(|x| (x * 8.0).round()).collect()
}

fn dots(name: &str, f: impl Fn(&[f32], &[f32]) -> f32) {
    let mut rng = Rng::new(1);
    for n in 0..200 {
        let (x, y) = (numbers(n, &mut rng), numbers(n, &mut rng));
        let sum: f32 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
        assert_eq!(f(&x, &y), sum, "{name} {n}");
    }
}

#[test]
fn portable() {
    dots("plain", portable::dot);
    let cpu = Cpu::detect();
    dots("library", |x, y| cpu.run(|| portable::dot(x, y)));
    if let Some(wide) = Avx512::detect() {
        dots("avx512", |x, y| wide.run(|| portable::dot(x, y)));
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
#[test]
fn sve() {
    let sve = nightly::sve::Sve::detect();
    assert!(sve.is_some() || !needed("sve"));
    if let Some(sve) = sve {
        dots("sve", |x, y| sve.dot(x, y));
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn amx() {
    use nightly::amx::{Amx, Groups, Rows, plain};
    let amx = Amx::detect();
    assert!(amx.is_some() || !needed("amx"));
    let Some(amx) = amx else { return };
    let mut rng = Rng::new(2);
    let mut byte = || rng.below(256) as u8;
    for steps in [0, 1, 2, 7] {
        let mut rows = |_| -> Rows {
            std::array::from_fn(|_| std::array::from_fn(|_| byte()))
        };
        let a: Vec<Rows> = (0..2 * steps).map(&mut rows).collect();
        let b = (0..2 * steps).map(rows);
        let b: Vec<Groups> =
            b.map(|b| b.map(|b| b.map(u8::cast_signed))).collect();
        let (a, b) = (a.split_at(steps), b.split_at(steps));
        let (a, b) = ([a.0, a.1], [b.0, b.1]);
        assert_eq!(amx.product(a, b), plain(a, b), "{steps} steps");
    }
}
