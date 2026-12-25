#[cfg_attr(feature = "starter", path = "../exercises/ex2_copy.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_copy.rs")]
mod answer;

use answer::{Costs, rows_to_pack};

#[test]
fn large_tiles_need_more_rows() {
    let costs =
        Costs { copy: 1.0, packed: 0.066, direct: 0.36, tile: 6 };
    assert_eq!(rows_to_pack(&costs), Some(4));
    let costs = Costs { copy: 0.1, packed: 0.3, direct: 0.5, tile: 8 };
    assert_eq!(rows_to_pack(&costs), Some(6), "the tile was forgotten");
}

#[test]
fn sometimes_never() {
    let costs = Costs { copy: 1.0, packed: 0.5, direct: 0.5, tile: 4 };
    assert_eq!(rows_to_pack(&costs), None);
}
