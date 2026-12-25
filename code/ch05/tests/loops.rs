//! All versions of a loop give the same result.

use ch05::*;
use tensor::testing::Rng;
use tensor::{Layout, View, ViewMut};

fn numbers(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.unit()).collect()
}

#[test]
fn axpy() {
    let mut rng = Rng::new(1);
    for n in 0..40 {
        let (x, y) =
            (numbers(&mut rng, n + 3), numbers(&mut rng, n + 1));
        let mut expected = y.clone();
        for i in 0..n {
            expected[i] += 0.3 * x[i];
        }
        for f in [
            axpy_index,
            axpy_resliced,
            axpy_zip,
            axpy_exact,
            axpy_chunks,
            axpy_unchecked,
        ] {
            let mut found = y.clone();
            f(n, 0.3, &x, &mut found);
            assert_eq!(found, expected);
        }
        let mut found = Owned { data: y.clone() };
        axpy_owned(n, 0.3, &Owned { data: x.clone() }, &mut found);
        assert_eq!(found.data, expected);

        let layout = Layout::contiguous(&[n]).unwrap();
        let from = View::new(&x, layout).unwrap();
        let mut found = y.clone();
        axpy_views(
            n,
            0.3,
            from,
            ViewMut::new(&mut found, layout).unwrap(),
        );
        assert_eq!(found, expected);
        let mut found = y.clone();
        axpy_called(n, 0.3, (&x, layout), (&mut found, layout));
        assert_eq!(found, expected);
        let mut found = y.clone();
        axpy_rows(0.3, from, ViewMut::new(&mut found, layout).unwrap())
            .unwrap();
        assert_eq!(found, expected);
    }
}

#[test]
fn others() {
    let mut rng = Rng::new(2);
    for n in 2..40 {
        let x = numbers(&mut rng, n);
        assert_eq!(sum_index(n, &x), sum_unchecked(n, &x));
        let table: Vec<u32> = (0..n as u32).map(|n| n * n).collect();
        let list: Vec<u32> =
            (0..50).map(|_| rng.below(n) as u32).collect();
        let found = Indices::new(&list).gather(&table);
        assert_eq!(gather_index(&table, &list), found);
        let found = Indices::new(&list).sum_floats(&x);
        assert_eq!(gather_floats(&x, &list), found);

        let text: Vec<u8> = (0..n).map(|n| n as u8 % 7).collect();
        let (mut a, mut b) = ([0; 256], [0; 256]);
        count_slice(&text, &mut a);
        count_array(&text, &mut b);
        assert_eq!(a, b);

        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        smooth_index(&x, &mut a);
        smooth_windows(&x, &mut b);
        assert_eq!(a, b);
    }
    let b = numbers(&mut rng, 30);
    let (mut c, mut d) = (vec![1.0; 20], vec![1.0; 20]);
    row_index(10, (1, 2), 0.5, &b, &mut c);
    row_slices(10, (1, 2), 0.5, &b, &mut d);
    assert_eq!(c, d);
}

#[test]
fn too_long() {
    let x = [1.0; 4];
    for f in [
        axpy_index,
        axpy_resliced,
        axpy_zip,
        axpy_exact,
        axpy_chunks,
        axpy_unchecked,
    ] {
        let run =
            std::panic::catch_unwind(|| f(5, 1.0, &x, &mut [0.0; 9]));
        assert!(run.is_err());
    }
}

#[test]
#[should_panic]
fn index_outside() {
    Indices::new(&[0, 4]).gather(&[1; 4]);
}

#[test]
fn no_indices() {
    assert_eq!(Indices::new(&[]).gather(&[]), 0);
}

#[test]
fn products() {
    let mut rng = Rng::new(3);
    for n in 0..9 {
        let a = numbers(&mut rng, n * n);
        let b = numbers(&mut rng, n * n);
        let mut expected = vec![1.0; n * n];
        product_index(n, &a, &b, &mut expected);
        for f in [product_unchecked, product_rows] {
            let mut found = vec![1.0; n * n];
            f(n, &a, &b, &mut found);
            assert_eq!(found, expected);
        }
    }
}

#[test]
#[should_panic(expected = "too large")]
fn overflow() {
    product_unchecked(1 << (usize::BITS / 2), &[], &[], &mut []);
}
