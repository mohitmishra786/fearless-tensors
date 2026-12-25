#[cfg_attr(feature = "starter", path = "../exercises/ex4_block.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_block.rs"
)]
mod answer;

use answer::{block, calculated};

#[test]
fn whole_panels() {
    let m = 1032;
    let found = calculated(m, block(128, 6), 6);
    assert_eq!(found, m, "{m} rows are calculated as {found}");
    for tile in [1, 4, 6, 8, 200] {
        let rows = block(128, tile);
        assert!(rows > 0 && rows.is_multiple_of(tile));
        assert!(rows <= 128.max(tile), "the block is too large");
    }
}
