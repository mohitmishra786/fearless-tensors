#[cfg_attr(feature = "starter", path = "../exercises/ex3_blocks.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_blocks.rs"
)]
mod answer;

use answer::blocks;

#[test]
fn half_of_each_cache() {
    for (caches, tile, expected) in [
        ([32 << 10, 512 << 10], [4, 8], (512, 128)),
        ([64 << 10, 1 << 20], [4, 8], (1024, 128)),
        ([48 << 10, 2 << 20], [6, 16], (384, 678)),
    ] {
        let (depth, rows) = blocks(caches, tile);
        assert!(
            depth * tile[1] * 4 <= caches[0] / 2
                && rows * depth * 4 <= caches[1] / 2,
            "more than half of a cache: {depth}, {rows}"
        );
        assert_eq!((depth, rows), expected);
    }
}
