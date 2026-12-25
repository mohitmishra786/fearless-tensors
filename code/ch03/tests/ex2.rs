#[cfg_attr(feature = "starter", path = "../exercises/ex2_stride.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_stride.rs"
)]
mod answer;

use answer::{Copy, accepts};
use tensor::{Layout, View, ViewMut};

fn right(from: View<'_, f32>, mut to: ViewMut<'_, f32>) {
    for i in 0..from.shape()[0] {
        for j in 0..from.shape()[1] {
            to[[i, j]] = from[[i, j]];
        }
    }
}

fn ignores_the_strides(from: View<'_, f32>, to: ViewMut<'_, f32>) {
    let start = from.layout().offset();
    let plain = Layout::contiguous(from.shape()).unwrap();
    let plain = View::new(&from.data()[start..], plain).unwrap();
    right(plain, to);
}

fn exchanges_the_index(from: View<'_, f32>, mut to: ViewMut<'_, f32>) {
    for i in 0..from.shape()[0] {
        for j in 0..from.shape()[1] {
            if let Some(&x) = from.get(&[j, i]) {
                to[[i, j]] = x;
            }
        }
    }
}

fn repeats_the_first_row(
    from: View<'_, f32>,
    mut to: ViewMut<'_, f32>,
) {
    for i in 0..from.shape()[0] {
        for j in 0..from.shape()[1] {
            to[[i, j]] = from[[0, j]];
        }
    }
}

fn misses_the_last_row(from: View<'_, f32>, to: ViewMut<'_, f32>) {
    let rows = from.shape()[0] - 1;
    let to = to.slice(0, 0..rows).unwrap();
    right(from.slice(0, 0..rows).unwrap(), to);
}

#[test]
fn accepts_a_right_copy() {
    assert!(accepts(right));
}

#[test]
fn refuses_wrong_copies() {
    let wrong: [(&str, Copy); 4] = [
        ("ignores the strides", ignores_the_strides),
        ("exchanges the index", exchanges_the_index),
        ("repeats the first row", repeats_the_first_row),
        ("misses the last row", misses_the_last_row),
    ];
    for (name, copy) in wrong {
        assert!(!accepts(copy), "accepted a copy that {name}");
    }
}
