#[cfg_attr(
    feature = "starter",
    path = "../exercises/ex2_contiguous.rs"
)]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_contiguous.rs"
)]
mod answer;

use answer::is_contiguous;
use tensor::Layout;

#[test]
fn rows_with_gaps() {
    let all = Layout::contiguous(&[4, 6]).unwrap();
    assert!(is_contiguous(&all));
    let left = all.stepped(1, 0, 3, 1).unwrap();
    assert!(!is_contiguous(&left), "rows with gaps between them");
}

#[test]
fn one_row_of_a_wide_matrix() {
    let all = Layout::contiguous(&[4, 6]).unwrap();
    let row = all.stepped(0, 2, 1, 1).unwrap();
    let part = row.stepped(1, 1, 3, 1).unwrap();
    assert!(is_contiguous(&part));
}

#[test]
fn a_column_and_a_transpose() {
    let all = Layout::contiguous(&[4, 6]).unwrap();
    let column = all.stepped(1, 0, 1, 1).unwrap();
    assert!(!is_contiguous(&column));
    assert!(!is_contiguous(&all.transposed(0, 1).unwrap()));
}

#[test]
fn nothing_at_all() {
    let all = Layout::contiguous(&[4, 6]).unwrap();
    let none = all.stepped(1, 0, 0, 1).unwrap();
    assert!(is_contiguous(&none));
}

/// The same question for every element: is number n at offset + n?
#[test]
fn agrees_with_counting() {
    for shape in [[2, 3, 4], [1, 3, 4], [2, 1, 4], [2, 3, 1]] {
        let all = Layout::contiguous(&shape).unwrap();
        for (d, &size) in shape.iter().enumerate() {
            for count in 1..=size {
                for (a, b) in [(0, 0), (0, 1), (1, 2), (0, 2)] {
                    let l = all.stepped(d, 0, count, 1).unwrap();
                    let l = l.transposed(a, b).unwrap();
                    assert_eq!(is_contiguous(&l), counted(&l), "{l:?}");
                }
            }
        }
    }
}

fn counted(l: &Layout) -> bool {
    let mut next = l.offset();
    let s = l.shape();
    for i in 0..s[0] {
        for j in 0..s[1] {
            for k in 0..s[2] {
                if l.position(&[i, j, k]) != Some(next) {
                    return false;
                }
                next += 1;
            }
        }
    }
    true
}
