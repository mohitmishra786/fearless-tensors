#[cfg_attr(feature = "starter", path = "../exercises/ex3_allocate.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_allocate.rs"
)]
mod answer;

use answer::padded_bytes;

#[test]
fn sizes_that_fit() {
    assert_eq!(padded_bytes(2, 3, 10), Some(2 * 3 * 64));
    assert_eq!(padded_bytes(2, 3, 16), Some(2 * 3 * 64));
    assert_eq!(padded_bytes(2, 3, 17), Some(2 * 3 * 128));
}

#[test]
fn no_matrix_needs_no_memory() {
    assert_eq!(padded_bytes(0, 3, 10), Some(0));
}

#[test]
fn sizes_that_do_not_fit() {
    for (batch, rows, columns) in [
        (1 << 40, 1 << 20, 16),
        ((1 << 58) + 3, 1, 16),
        (1, 1, 1 << 62),
        (1, 1, usize::MAX / 4),
    ] {
        assert_eq!(padded_bytes(batch, rows, columns), None);
    }
}
