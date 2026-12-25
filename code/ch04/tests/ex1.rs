#[cfg_attr(feature = "starter", path = "../exercises/ex1_setup.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_setup.rs"
)]
mod answer;

use answer::time_after_setup;
use std::cell::Cell;

#[test]
fn only_the_kernel() {
    let now = Cell::new(0.0);
    let pass = |ns| now.set(now.get() + ns);
    let setup = || {
        pass(1000.0);
        vec![3, 1, 2]
    };
    let kernel = |mut x: Vec<i32>| {
        pass(10.0);
        assert_eq!(x, [3, 1, 2], "an input was used twice");
        x.sort_unstable();
    };
    let ns = time_after_setup(|| now.get(), setup, kernel);
    assert_eq!(ns, 10.0, "the copy was measured too");
}
