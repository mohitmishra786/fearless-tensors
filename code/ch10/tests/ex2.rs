#[cfg_attr(feature = "starter", path = "../exercises/ex2_smallest.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_smallest.rs"
)]
mod answer;

use answer::smallest;

fn alone(n: usize, step: f64) -> f64 {
    (n * n * n) as f64 * step
}

#[test]
fn threads_win_from_here_on() {
    // the time to start in cycles, the cycles per step, the threads
    for (start, step, threads) in
        [(10_000.0, 0.1, 4), (100_000.0, 0.1, 4), (10_000.0, 0.2, 2)]
    {
        let n = smallest(start, step, threads);
        let together = |n| start + alone(n, step) / threads as f64;
        assert!(
            together(n) < alone(n, step),
            "the threads still lose at n = {n}"
        );
        assert!(
            together(n - 1) >= alone(n - 1, step),
            "they win already at n = {}",
            n - 1
        );
    }
}
