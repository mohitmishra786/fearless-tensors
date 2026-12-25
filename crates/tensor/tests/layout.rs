//! Every operation on a layout against a plain list of positions.

use tensor::{Layout, MAX_DIMS, Tensor, TensorError, View};

/// All positions in the order of the index, by nested loops.
fn positions(l: &Layout) -> Vec<usize> {
    let mut shape = [1; MAX_DIMS];
    let dims = l.shape().len();
    shape[..dims].copy_from_slice(l.shape());
    let mut all = Vec::new();
    for a in 0..shape[0] {
        for b in 0..shape[1] {
            for c in 0..shape[2] {
                for d in 0..shape[3] {
                    let index = [a, b, c, d];
                    all.push(l.position(&index[..dims]).unwrap());
                }
            }
        }
    }
    all
}

/// Transposed and sliced versions of a layout with three dimensions.
fn variants(l: &Layout) -> Vec<Layout> {
    let mut all = vec![*l];
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        all.push(l.transposed(a, b).unwrap());
    }
    for base in all.clone() {
        for d in 0..3 {
            let size = base.shape()[d];
            all.push(base.stepped(d, 1, 1, 1).unwrap());
            all.push(base.stepped(d, 0, size - 1, 1).unwrap());
            all.push(base.stepped(d, 0, 2, size as isize - 1).unwrap());
            all.push(base.stepped(d, size - 1, size, -1).unwrap());
        }
    }
    all
}

/// Every way to write n as a product of `dims` sizes.
fn factors(n: usize, dims: usize) -> Vec<Vec<usize>> {
    if dims == 0 {
        return if n == 1 { vec![vec![]] } else { vec![] };
    }
    let mut all = Vec::new();
    for size in (1..=n).filter(|s| n.is_multiple_of(*s)) {
        for mut rest in factors(n / size, dims - 1) {
            rest.insert(0, size);
            all.push(rest);
        }
    }
    all
}

// ANCHOR: brute_force
/// If strides for this shape exist, then the stride of dimension d is
/// the way from element 0 to the element with a single 1 at place d.
/// Calculate these strides from the list of positions, and see whether
/// they lead through the whole list.
fn reshape_by_search(old: &Layout, shape: &[usize]) -> Option<Layout> {
    let list = positions(old);
    let mut stride = vec![1; shape.len()];
    let mut weight = 1;
    for d in (0..shape.len()).rev() {
        if shape[d] > 1 {
            stride[d] = list[weight] as isize - list[0] as isize;
        }
        weight *= shape[d];
    }
    let new = Layout::with_strides(shape, &stride, list[0]).ok()?;
    (positions(&new) == list).then_some(new)
}
// ANCHOR_END: brute_force

#[test]
fn reshape_agrees_with_a_search() {
    let sizes: &[[usize; 3]] = if cfg!(miri) {
        &[[2, 3, 2]]
    } else {
        &[[4, 3, 4], [2, 3, 4], [6, 2, 3], [3, 3, 3]]
    };
    let (mut allowed, mut refused) = (0, 0);
    for shape in sizes {
        for old in variants(&Layout::contiguous(shape).unwrap()) {
            for dims in 0..=MAX_DIMS {
                for new in factors(old.len(), dims) {
                    let found = old.reshaped(&new);
                    match reshape_by_search(&old, &new) {
                        Some(by_search) => {
                            let found = found.unwrap();
                            assert_eq!(
                                positions(&found),
                                positions(&by_search)
                            );
                            allowed += 1;
                        }
                        None => {
                            assert_eq!(
                                found,
                                Err(TensorError::NeedsCopy),
                                "{old:?} as {new:?}"
                            );
                            refused += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(allowed > 50 && refused > 50, "{allowed} {refused}");
}

#[test]
fn transpose_and_step_follow_the_index() {
    let base = Layout::contiguous(&[2, 3, 4]).unwrap();
    let t = base.transposed(0, 2).unwrap();
    let s = base.stepped(2, 3, 2, -2).unwrap();
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                assert_eq!(
                    t.position(&[k, j, i]),
                    base.position(&[i, j, k])
                );
            }
            for k in 0..2 {
                assert_eq!(
                    s.position(&[i, j, k]),
                    base.position(&[i, j, 3 - 2 * k])
                );
            }
        }
    }
}

#[test]
fn contiguous_means_that_positions_count_up() {
    for l in variants(&Layout::contiguous(&[3, 2, 4]).unwrap()) {
        let list = positions(&l);
        let counted = list.windows(2).all(|w| w[1] == w[0] + 1);
        assert_eq!(l.is_contiguous(), counted, "{l:?}");
    }
}

#[test]
fn arguments_outside_are_refused() {
    let l = Layout::contiguous(&[3, 4]).unwrap();
    let outside = Err(TensorError::OutOfRange);
    assert_eq!(l.transposed(0, 2), outside);
    assert_eq!(l.stepped(2, 0, 1, 1), outside);
    assert_eq!(l.stepped(1, 0, 5, 1), outside);
    assert_eq!(l.stepped(1, 4, 1, 1), outside);
    assert_eq!(l.stepped(1, 1, 3, -1), outside);
    assert_eq!(l.stepped(1, 0, 2, 4), outside);
    assert_eq!(l.stepped(1, usize::MAX, 2, 1), outside);
    assert_eq!(l.stepped(1, 0, usize::MAX, isize::MIN), outside);
    assert_eq!(l.stepped(1, 0, usize::MAX, 0), outside);
    assert!(l.stepped(1, 9, 0, 1).unwrap().is_empty());
    assert_eq!(l.position(&[3, 0]), None);
    assert_eq!(l.position(&[0]), None);
    assert_eq!(
        l.stepped(0, 0, 1, isize::MAX),
        Err(TensorError::TooLarge)
    );
    assert_eq!(
        l.reshaped(&[5, 2]),
        Err(TensorError::Count { expected: 12, found: 10 })
    );
}

#[test]
fn sizes_that_do_not_fit() {
    let huge = isize::MAX as usize;
    let too_large = Err(TensorError::TooLarge);
    assert_eq!(Layout::contiguous(&[huge, 2]), too_large);
    assert_eq!(Layout::contiguous(&[usize::MAX]), too_large);
    assert_eq!(Layout::contiguous(&[huge, 0, huge]), too_large);
    assert_eq!(
        Layout::contiguous(&[1; 5]),
        Err(TensorError::Dimensions(5))
    );
    let max = isize::MAX;
    assert!(Layout::with_strides(&[2], &[max], 0).is_ok());
    for (shape, stride, offset) in [
        ([2, 2], [max, 1], 0),
        ([3, 1], [max, 1], 0),
        ([2, 1], [-1, 1], 0),
        ([2, 1], [1, 1], usize::MAX),
    ] {
        assert_eq!(
            Layout::with_strides(&shape, &stride, offset),
            Err(TensorError::OutOfRange)
        );
    }
}

#[test]
fn a_view_stays_inside_its_buffer() {
    let data = [0.0_f32; 12];
    let l = Layout::contiguous(&[3, 4]).unwrap();
    assert!(View::new(&data, l).is_ok());
    assert!(View::new(&data[..11], l).is_err());
    let back = Layout::with_strides(&[3], &[-4], 8).unwrap();
    assert!(View::new(&data[..9], back).is_ok());
    assert!(View::new(&data[..8], back).is_err());
}

#[test]
fn tensors_without_elements() {
    let t = Tensor::<f32>::zeros(&[3, 0]).unwrap();
    assert!(t.view().is_empty());
    assert!(t.as_slice().is_empty());
    assert_eq!(t.view().iter().count(), 0);
    let t = t.view();
    assert_eq!(t.transpose(0, 1).unwrap().shape(), &[0, 3]);
    assert_eq!(t.reshape(&[0, 7]).unwrap().shape(), &[0, 7]);
    assert_eq!(format!("{t}"), "");
}

#[test]
fn a_scalar_has_one_element() {
    let t = Tensor::from_slice(&[], &[5]).unwrap();
    assert_eq!(t.view().iter().copied().collect::<Vec<_>>(), [5]);
    assert_eq!(t.view().reshape(&[1, 1]).unwrap()[[0, 0]], 5);
}

#[test]
fn an_impossible_request_is_an_error() {
    let out_of_memory = Some(TensorError::OutOfMemory);
    // more bytes than an address can count
    let error = Tensor::<f32>::zeros(&[usize::MAX / 8 + 1]).err();
    assert_eq!(error, out_of_memory);
    // Refused by the system. Miri has no such refusal, it stops. And
    // with 32 bits, a system may have what we ask for.
    if !cfg!(miri) && cfg!(target_pointer_width = "64") {
        let error = Tensor::<f32>::zeros(&[usize::MAX / 16]).err();
        assert_eq!(error, out_of_memory);
    }
}

#[test]
fn a_clone_is_independent_and_aligned() {
    let mut a = Tensor::from_fn(&[5, 3], |n| n as f32).unwrap();
    let b = a.clone();
    a.as_mut_slice()[4] = -1.0;
    assert_eq!(a[[1, 1]], -1.0);
    assert_eq!(b[[1, 1]], 4.0);
    if !cfg!(miri) {
        assert_eq!(b.as_slice().as_ptr().addr() % tensor::ALIGNMENT, 0);
    }
}

#[test]
fn printing() {
    let t = Tensor::from_fn(&[2, 2, 2], |n| n as f32).unwrap();
    assert_eq!(
        format!("{:.1}", t.view()),
        "0.0 1.0\n2.0 3.0\n\n4.0 5.0\n6.0 7.0"
    );
}
