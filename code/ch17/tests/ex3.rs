#[cfg_attr(feature = "starter", path = "../exercises/ex3_border.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_border.rs"
)]
mod answer;

use answer::border;
use tensor::TensorError;

#[test]
fn a_result() {
    let mut to = 5;
    assert_eq!(border(&mut to, || Ok::<_, TensorError>(7)), 0);
    assert_eq!(to, 7);
}

#[test]
fn an_error() {
    let mut to = 5;
    let code = border(&mut to, || Err(TensorError::OutOfRange));
    assert_eq!((code, to), (1, 5), "the result was changed");
}

/// An error that panics when it is dropped
struct Loud;

impl Drop for Loud {
    fn drop(&mut self) {
        panic!("dropped");
    }
}

#[test]
fn a_panic_at_the_end() {
    if !cfg!(feature = "starter") {
        let mut to = 5;
        assert_eq!(border(&mut to, || Err(Loud)), 2);
        assert_eq!(to, 5, "the result was changed");
    }
}

#[test]
fn a_panic() {
    let mut to = 5;
    let x = [1, 2];
    let past = std::hint::black_box(2);
    let code = border(&mut to, || Ok::<_, TensorError>(x[past]));
    assert_eq!((code, to), (2, 5), "the result was changed");
}
