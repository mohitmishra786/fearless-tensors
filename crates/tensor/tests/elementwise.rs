//! `zip_with` and `update` against loops over all indices.

use tensor::testing::Rng;
use tensor::{Layout, Tensor, TensorError, View, update, zip_with};

fn tensor(shape: &[usize]) -> Tensor<f32> {
    Rng::new(7).tensor(shape).unwrap()
}

/// The element that a small view has at an index of a larger shape
fn repeated(v: &View<'_, f32>, index: [usize; 2]) -> f32 {
    let missing = 2 - v.shape().len();
    let sizes = v.shape().iter();
    let small = index[missing..].iter().zip(sizes);
    let small: Vec<_> = small.map(|(&i, &n)| i.min(n - 1)).collect();
    *v.get(&small).unwrap()
}

#[test]
fn all_pairs_of_shapes() {
    let f = |a: f32, b: f32| a - 2.0 * b;
    let shapes: [&[usize]; 7] =
        [&[3, 5], &[1, 5], &[3, 1], &[1, 1], &[5], &[1], &[]];
    for a in shapes.map(tensor) {
        for b in shapes.map(tensor) {
            let (a, b) = (a.view(), b.view());
            let mut c = tensor(&[3, 5]);
            zip_with(a, b, c.view_mut(), f).unwrap();
            let mut in_place = Tensor::zeros(&[3, 5]).unwrap();
            update(in_place.view_mut(), a, |_, a| a).unwrap();
            update(in_place.view_mut(), b, f).unwrap();
            for i in 0..3 {
                for j in 0..5 {
                    let index = [i, j];
                    let (a, b) =
                        (repeated(&a, index), repeated(&b, index));
                    assert_eq!(c[index], f(a, b));
                    assert_eq!(in_place[index], f(a, b));
                }
            }
        }
    }
}

#[test]
fn columns_and_gaps() {
    let a = tensor(&[5, 3]);
    let turned = a.view().transpose(0, 1).unwrap();
    let wide = tensor(&[3, 10]);
    let steps = wide.view().step(1, 9, 5, -2).unwrap();
    let mut c = Tensor::zeros(&[3, 5]).unwrap();
    zip_with(turned, steps, c.view_mut(), |a, b| a * b).unwrap();
    for i in 0..3 {
        for j in 0..5 {
            assert_eq!(c[[i, j]], a[[j, i]] * wide[[i, 9 - 2 * j]]);
        }
    }
    let columns = c.view_mut().transpose(0, 1).unwrap();
    let error = update(columns, a.view(), |a, b| a + b);
    assert_eq!(error, Err(TensorError::NotContiguous));
}

#[test]
fn more_dimensions() {
    let a = Tensor::from_fn(&[2, 1, 4], |n| n as f32).unwrap();
    let b = Tensor::from_fn(&[3, 1], |n| 10.0 * n as f32).unwrap();
    let mut c = Tensor::zeros(&[2, 3, 4]).unwrap();
    zip_with(a.view(), b.view(), c.view_mut(), |a, b| a + b).unwrap();
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                let sum = (4 * i + k + 10 * j) as f32;
                assert_eq!(c[[i, j, k]], sum);
            }
        }
    }
}

#[test]
fn shapes_that_do_not_fit() {
    let layout = Layout::contiguous(&[3, 1]).unwrap();
    let error = TensorError::Count { expected: 4, found: 3 };
    assert_eq!(layout.broadcast(&[4, 5]).err(), Some(error));
    let error = TensorError::Dimensions(2);
    assert_eq!(layout.broadcast(&[3]).err(), Some(error));
}

/// Many indices lead to one element, so there is no view that writes.
#[test]
fn nobody_writes_to_a_repeated_element() {
    let one = Layout::contiguous(&[1]).unwrap();
    let many = one.broadcast(&[4]).unwrap();
    assert_eq!(many.strides(), [0]);
    let error = tensor::ViewMut::new(&mut [0.0], many).err();
    assert_eq!(error, Some(TensorError::Overlap));
}

#[test]
fn nothing_to_do() {
    let empty = Tensor::<f32>::zeros(&[0, 5]).unwrap();
    let mut c = empty.clone();
    zip_with(empty.view(), empty.view(), c.view_mut(), |a, _| a)
        .unwrap();
    let mut c = Tensor::<f32>::zeros(&[2, 0]).unwrap();
    let one = tensor(&[1]);
    update(c.view_mut(), one.view(), |_, b| b).unwrap();
}
