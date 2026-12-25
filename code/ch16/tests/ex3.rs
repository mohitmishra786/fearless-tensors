#[cfg_attr(feature = "starter", path = "../exercises/ex3_letters.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_letters.rs"
)]
mod answer;

use answer::complete;

#[test]
fn letters_in_pieces() {
    let text = "Zoë says: 日本 🦀!";
    for size in 1..6 {
        let mut rest = Vec::new();
        let mut shown = String::new();
        for token in text.as_bytes().chunks(size) {
            shown += &complete(&mut rest, token);
        }
        assert_eq!(shown, text, "a letter was broken");
        assert!(rest.is_empty());
    }
}

#[test]
fn a_letter_waits_for_its_end() {
    let mut rest = Vec::new();
    assert_eq!(complete(&mut rest, &[b'a', 0xc3]), "a");
    assert_eq!(complete(&mut rest, &[]), "");
    assert_eq!(complete(&mut rest, &[0xab, b'b']), "ëb");
}

#[test]
fn wrong_bytes_do_not_stop_it() {
    let mut rest = Vec::new();
    let found = complete(&mut rest, &[b'a', 0xff, 0xfe, b'b']);
    assert_eq!(found, "a\u{fffd}\u{fffd}b");
    // The start of a letter, and then another letter
    assert_eq!(complete(&mut rest, &[0xc3]), "");
    assert_eq!(complete(&mut rest, b"c"), "\u{fffd}c");
}
