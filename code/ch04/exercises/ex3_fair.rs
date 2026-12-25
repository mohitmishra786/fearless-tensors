//! Exercise 3. Compare two functions on a machine that gets slower while
//! the program runs. Return how many times longer the second one takes.
//!
//! Fails with: the machine was compared and not the functions

/// The time of `b` divided by the time of `a`. `now` reads the clock.
pub fn ratio(
    mut now: impl FnMut() -> f64,
    mut a: impl FnMut(),
    mut b: impl FnMut(),
) -> f64 {
    let mut time = |f: &mut dyn FnMut()| {
        let start = now();
        for _ in 0..100 {
            f();
        }
        now() - start
    };
    let first = time(&mut a);
    let second = time(&mut b);
    second / first
}
