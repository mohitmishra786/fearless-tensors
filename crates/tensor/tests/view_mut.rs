//! Views that write. Miri runs these tests too.

use std::thread;
use tensor::{Layout, Tensor, TensorError, ViewMut};

fn numbers(shape: &[usize]) -> Tensor<i32> {
    Tensor::from_fn(shape, |n| n as i32).unwrap()
}

#[test]
fn two_columns_at_once() {
    let mut t = numbers(&[3, 4]);
    let (mut left, mut right) = t.view_mut().split_at(1, 1).unwrap();
    for i in 0..3 {
        let (a, b) = (&mut left[[i, 0]], &mut right[[i, 2]]);
        std::mem::swap(a, b);
    }
    assert_eq!(t.as_slice(), [3, 1, 2, 0, 7, 5, 6, 4, 11, 9, 10, 8]);
}

#[test]
fn every_split_covers_every_element_once() {
    for d in 0..3 {
        let size = [2, 3, 4][d];
        for at in 0..=size {
            let mut t = numbers(&[2, 3, 4]);
            let (a, b) = t.view_mut().split_at(d, at).unwrap();
            // all references live at the same time
            let all: Vec<&mut i32> = a.into_iter().chain(b).collect();
            assert_eq!(all.len(), 24);
            for x in all {
                *x += 100;
            }
            let expected: Vec<i32> = (100..124).collect();
            assert_eq!(t.as_slice(), expected);
        }
    }
}

#[test]
fn splits_outside_are_refused() {
    let mut t = numbers(&[2, 3]);
    let mut v = t.view_mut();
    let outside = Some(TensorError::OutOfRange);
    assert_eq!(v.reborrow().split_at(2, 0).err(), outside);
    assert_eq!(v.reborrow().split_at(1, 4).err(), outside);
    assert_eq!(v.reborrow().step(1, 0, 3, 0).err(), outside);
    #[expect(clippy::reversed_empty_ranges)]
    let backwards = v.slice(0, 2..1).err();
    assert_eq!(backwards, outside);
}

#[test]
fn layouts_that_meet_are_refused() {
    let mut data = [0; 12];
    for (shape, stride, injective) in [
        (vec![3, 4], vec![4, 1], true),
        (vec![4, 3], vec![1, 4], true),
        (vec![3, 4], vec![3, 1], false),
        (vec![4], vec![0], false),
        (vec![1], vec![0], true),
        (vec![0, 4], vec![0, 0], true),
        (vec![3, 2], vec![2, 3], false), // too careful
    ] {
        let l = Layout::with_strides(&shape, &stride, 0).unwrap();
        assert_eq!(l.is_injective(), injective, "{l:?}");
        let view = ViewMut::new(&mut data, l);
        assert_eq!(view.is_ok(), injective);
    }
    let l = Layout::contiguous(&[13]).unwrap();
    let error = ViewMut::new(&mut data, l).err();
    assert_eq!(error, Some(TensorError::OutOfRange));
}

/// Compare with a list of all positions, for many small layouts.
#[test]
fn injective_is_never_wrong() {
    let top = if cfg!(miri) { 3 } else { 6 };
    let mut careful = 0;
    for rows in 1..4 {
        for columns in 1..4 {
            for a in -top..=top {
                for b in -top..=top {
                    let l = Layout::with_strides(
                        &[rows, columns],
                        &[a, b],
                        40,
                    )
                    .unwrap();
                    let mut all: Vec<_> = (0..rows)
                        .flat_map(|i| (0..columns).map(move |j| [i, j]))
                        .map(|index| l.position(&index).unwrap())
                        .collect();
                    all.sort_unstable();
                    all.dedup();
                    let different = all.len() == rows * columns;
                    assert!(different || !l.is_injective(), "{l:?}");
                    careful +=
                        usize::from(different != l.is_injective());
                }
            }
        }
    }
    assert!(careful > 0);
}

#[test]
fn rows_as_slices() {
    let mut t = numbers(&[2, 3, 4]);
    let mut part = t.view_mut().slice(2, 1..3).unwrap();
    part.row_mut(&[1, 2]).unwrap().fill(-1);
    assert_eq!(part.row_mut(&[2, 0]), Err(TensorError::OutOfRange));
    assert_eq!(part.row_mut(&[0]), Err(TensorError::Dimensions(2)));
    let mut turned = part.transpose(1, 2).unwrap();
    assert_eq!(
        turned.row_mut(&[0, 0]),
        Err(TensorError::NotContiguous)
    );
    assert_eq!(t.view().row(&[1, 2]).unwrap(), [20, -1, -1, 23]);
    let mut none = Tensor::<i32>::zeros(&[2, 0]).unwrap();
    assert!(none.view_mut().row_mut(&[1]).unwrap().is_empty());
    assert_eq!(
        none.view_mut().row_mut(&[2]),
        Err(TensorError::OutOfRange)
    );
}

#[test]
fn reading_needs_all_elements_between() {
    let mut t = numbers(&[3, 4]);
    let (left, right) = t.view_mut().split_at(1, 2).unwrap();
    assert_eq!(left.view().err(), Some(TensorError::NotContiguous));
    assert_eq!(right.view().err(), Some(TensorError::NotContiguous));

    let (_, below) = t.view_mut().split_at(0, 1).unwrap();
    let turned = below.transpose(0, 1).unwrap();
    let turned = turned.step(0, 3, 4, -1).unwrap();
    let read = turned.view().unwrap();
    assert_eq!(
        read.iter().copied().collect::<Vec<_>>(),
        [7, 11, 6, 10, 5, 9, 4, 8]
    );
    let none = turned.slice(1, 0..0).unwrap();
    assert!(none.view().unwrap().is_empty());
}

#[test]
fn reshape_and_write() {
    let mut t = numbers(&[4, 6]);
    let mut v = t.view_mut().reshape(&[2, 2, 6]).unwrap();
    v[[1, 1, 5]] = 99;
    *v.get_mut(&[0, 0, 0]).unwrap() = 98;
    assert_eq!(v.get(&[2, 0, 0]), None);
    assert_eq!(v[[0, 0, 0]], 98);
    assert_eq!(t[[3, 5]], 99);
    t[[0, 1]] = 97;
    assert_eq!(t.as_slice()[..2], [98, 97]);
}

#[test]
fn halves_go_to_two_threads() {
    let mut t = numbers(&[4, 6]);
    let (a, b) = t.view_mut().split_at(1, 3).unwrap();
    thread::scope(|s| {
        for (part, add) in [(a, 100), (b, 200)] {
            s.spawn(move || {
                for x in part {
                    *x += add;
                }
            });
        }
    });
    assert_eq!(t[[3, 2]], 120);
    assert_eq!(t[[3, 3]], 221);
}

#[test]
#[should_panic(expected = "[0, 3] is not in shape [2, 3]")]
fn a_wrong_index_panics() {
    let mut t = numbers(&[2, 3]);
    t.view_mut()[[0, 3]] = 1;
}

/// Elements that own memory are moved and dropped, not copied.
#[test]
fn strings() {
    let mut words = ["a", "b", "c", "d"].map(String::from);
    let l = Layout::contiguous(&[2, 2]).unwrap();
    let v = ViewMut::new(&mut words, l).unwrap();
    let (mut left, mut right) = v.split_at(1, 1).unwrap();
    std::mem::swap(&mut left[[0, 0]], &mut right[[1, 0]]);
    left[[1, 0]].push('!');
    assert_eq!(words, ["d", "b", "c!", "a"]);
}

#[test]
fn parts() {
    let mut t = Tensor::<u32>::zeros(&[7, 3]).unwrap();
    for (n, part) in t.view_mut().parts(0, 3).enumerate() {
        assert_eq!(part.shape(), [[3, 3], [3, 3], [1, 3]][n]);
        part.into_iter().for_each(|x| *x += n as u32 + 1);
    }
    for (n, x) in t.as_slice().iter().enumerate() {
        assert_eq!(*x, n as u32 / 9 + 1);
    }
    // Nothing to cut, a dimension that does not exist, and a size of 0
    let mut empty = Tensor::<u32>::zeros(&[0, 3]).unwrap();
    assert_eq!(empty.view_mut().parts(0, 3).count(), 0);
    assert_eq!(t.view_mut().parts(5, 3).count(), 0);
    assert_eq!(t.view_mut().parts(0, 0).count(), 7);
}
