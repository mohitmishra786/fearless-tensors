#[cfg_attr(feature = "starter", path = "../exercises/ex2_edge.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_edge.rs")]
mod answer;

use answer::panel_sum;

#[test]
fn whole_and_cut_panels() {
    let x: Vec<f32> = (0..30).map(|n| n as f32).collect();
    // Three rows of ten: a whole panel, then one with two columns.
    assert_eq!(panel_sum(&x, 10, 0, 8), 24.0 * 13.5);
    assert_eq!(panel_sum(&x, 10, 8, 8), 6.0 * 18.5);
    assert_eq!(panel_sum(&x, 10, 10, 8), 0.0);
}
