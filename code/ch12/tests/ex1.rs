#[cfg_attr(feature = "starter", path = "../exercises/ex1_scores.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_scores.rs"
)]
mod answer;

use answer::{too_large, too_small};
use ch12::softmax_naive;
use tensor::Cpu;

fn check(scores: Vec<f32>) {
    assert!(scores.iter().all(|x| x.is_finite()), "not finite");
    let mut naive = scores.clone();
    softmax_naive(&mut naive);
    assert!(
        naive.iter().any(|x| x.is_nan()),
        "the simple softmax has no problem with {scores:?}"
    );
    let mut ours = scores;
    Cpu::detect().softmax(&mut ours);
    let sum: f32 = ours.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "{ours:?}");
}

#[test]
fn infinity_divided_by_infinity() {
    let scores = too_large();
    check(scores);
}

#[test]
fn zero_divided_by_zero() {
    let scores = too_small();
    assert!(scores.iter().all(|x| *x < 0.0));
    check(scores);
}
