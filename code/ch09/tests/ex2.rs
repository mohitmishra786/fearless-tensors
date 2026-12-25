#[cfg_attr(feature = "starter", path = "../exercises/ex2_edge.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_edge.rs")]
mod answer;

use answer::add_tile;

#[test]
fn only_the_block() {
    const STRIDE: usize = 20;
    let tile = [[1.0; 16]; 6];
    for (rows, columns) in [(6, 16), (4, 16), (6, 10), (1, 1), (0, 5)] {
        let mut c = [0.0; 8 * STRIDE];
        add_tile(&tile, &mut c, STRIDE, rows, columns);
        for (n, x) in c.iter().enumerate() {
            let inside = n / STRIDE < rows && n % STRIDE < columns;
            if inside {
                assert_eq!(*x, 1.0, "an element of the block is wrong");
            } else {
                assert_eq!(
                    *x, 0.0,
                    "an element outside of the block has changed"
                );
            }
        }
    }
}
