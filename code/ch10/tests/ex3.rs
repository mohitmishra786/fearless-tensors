#[cfg_attr(feature = "starter", path = "../exercises/ex3_rows.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex3_rows.rs")]
mod answer;

use answer::shares;

#[test]
fn nobody_waits() {
    for (rows, threads, tile) in
        [(1040, 4, 6), (100, 3, 6), (13, 4, 6), (0, 2, 8), (64, 8, 8)]
    {
        let shares = shares(rows, threads, tile);
        assert_eq!(shares.len(), threads);
        assert_eq!(shares.iter().sum::<usize>(), rows);
        let tiles = |rows: &usize| rows.div_ceil(tile);
        let most = shares.iter().map(tiles).max().unwrap();
        let least = shares.iter().map(tiles).min().unwrap();
        assert!(
            most - least <= 1,
            "one thread has {most} tiles and another {least}"
        );
        // Only one share may end with a part of a tile.
        let parts =
            shares.iter().filter(|&&rows| rows % tile != 0).count();
        assert!(parts <= 1, "{parts} shares end inside of a tile");
    }
}
