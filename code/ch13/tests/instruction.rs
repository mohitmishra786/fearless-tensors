//! The model of the instruction, against the instruction.
use ch13::{dot_by_pairs, dot_f16c, pair};
use tensor::half::from_f16;
use tensor::testing::Rng;

#[test]
fn the_model_is_the_instruction() {
    let mut rng = Rng::new(1);
    let numbers = [0, 1, 127, 128, 200, 255];
    for _ in 0..1000 {
        let x = [0; 32].map(|_: u8| numbers[rng.below(6)]);
        let y = [0; 32].map(|_: u8| numbers[rng.below(6)] as i8);
        let pairs = x.as_chunks().0.iter().zip(y.as_chunks().0);
        let model = pairs.map(|(&x, &y)| i32::from(pair(x, y))).sum();
        assert_eq!(dot_by_pairs(&x, &y), model, "{x:?} {y:?}");
    }
}

#[test]
fn f16c_is_right() {
    for n in [0, 5, 8, 32, 77] {
        let x: Vec<u16> = (0..n).map(|i| 0x3c00 + i).collect();
        let y: Vec<f32> = (0..n).map(f32::from).collect();
        let Some(found) = dot_f16c(&x, &y) else { return };
        let exact: f32 =
            x.iter().zip(&y).map(|(x, y)| from_f16(*x) * y).sum();
        let error = (found - exact).abs();
        assert!(error <= 1e-5 * exact, "{found} {exact}");
    }
}
