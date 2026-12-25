//! The dot products of all levels against the exact one.

use tensor::testing::{Reference, Rng};
use tensor::{Cpu, TensorError};

fn exact(x: &[f32], y: &[f32]) -> Reference {
    let mut sum = Reference::default();
    x.iter().zip(y).for_each(|(x, y)| sum.add(*x, *y));
    sum
}

// ANCHOR: all_lengths
#[test]
fn all_lengths() {
    let mut rng = Rng::new(5);
    let largest = if cfg!(miri) { 70 } else { 300 };
    for cpu in [Cpu::plain(), Cpu::detect()] {
        println!("{:?}", cpu.level());
        for n in 0..largest {
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let y: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let found = cpu.dot(&x, &y).unwrap();
            assert!(
                exact(&x, &y).accepts(found).is_some(),
                "{n}: {found}"
            );
        }
    }
}
// ANCHOR_END: all_lengths

#[test]
fn other_lengths() {
    for cpu in [Cpu::plain(), Cpu::detect()] {
        let error = TensorError::Count { expected: 2, found: 3 };
        assert_eq!(cpu.dot(&[1.0; 2], &[1.0; 3]), Err(error));
    }
}

// ANCHOR: at_the_edge
/// A slice that ends where its memory ends, at every offset to a line.
#[test]
fn at_the_edge() {
    for cpu in [Cpu::plain(), Cpu::detect()] {
        for n in 0..40 {
            let x = vec![1.0_f32; 40].into_boxed_slice();
            assert_eq!(cpu.dot(&x[n..], &x[n..]), Ok((40 - n) as f32));
        }
    }
}
// ANCHOR_END: at_the_edge

#[test]
fn other_numbers_of_sums() {
    use tensor::kernels::dot;
    let x: Vec<f32> = (0..99).map(|n| n as f32).collect();
    let sum: f32 = x.iter().map(|x| x * x).sum();
    assert_eq!(dot::<8, 1>(&x, &x), sum);
    assert_eq!(dot::<4, 3>(&x, &x), sum);
    assert_eq!(dot::<1, 12>(&x, &x), sum);
}
