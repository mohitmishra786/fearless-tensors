//! Exercise 3. Compare two functions on a machine that gets slower while
//! the program runs. Return how many times longer the second one takes.
//!
//! Take the two in turns. Two calls in a row see nearly the same machine,
//! so their ratio is nearly right, and the median ignores the pairs in
//! which something else happened. If each round starts with the other
//! function, a steady change cancels as well.
//!
//! More samples do not repair the starter. All samples of `b` would
//! still be taken on the slower machine.

/// The time of `b` divided by the time of `a`. `now` reads the clock.
pub fn ratio(
    mut now: impl FnMut() -> f64,
    mut a: impl FnMut(),
    mut b: impl FnMut(),
) -> f64 {
    let mut time = |f: &mut dyn FnMut()| {
        let start = now();
        f();
        now() - start
    };
    let mut ratios: Vec<f64> = (0..101)
        .map(|round| {
            if round % 2 == 0 {
                let first = time(&mut a);
                time(&mut b) / first
            } else {
                let first = time(&mut b);
                first / time(&mut a)
            }
        })
        .collect();
    ratios.sort_by(f64::total_cmp);
    ratios[50]
}
