#[cfg_attr(
    feature = "starter",
    path = "../exercises/ex2_row_length.rs"
)]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_row_length.rs"
)]
mod answer;

use answer::row_length;
use ch06::cache::Cache;

#[test]
fn spreads_a_column() {
    for columns in [1, 16, 100, 512, 1000, 1024, 1025, 2048] {
        let row = row_length(columns, 16);
        assert!(
            row >= columns && row.is_multiple_of(16),
            "{columns}: {row}"
        );
        assert!(row < columns + 32, "{columns}: {row} is too long");
        let mut cache = Cache::new(32 * 1024, 8, 64);
        for _ in 0..2 {
            for i in 0..512 {
                cache.touch(4 * i * row);
            }
        }
        assert_eq!(
            cache.misses, 512,
            "{columns}: the column needs more sets"
        );
    }
}
