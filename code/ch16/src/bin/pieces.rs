//! How a text becomes tokens, one pair after the other.
#![forbid(unsafe_code)]

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let words = ch16::open()?.words;
    for text in ["a red dog", "The dogs barked", "Zoë"] {
        for tokens in words.steps(text) {
            let pieces = tokens.iter().skip(1).map(|&token| {
                let mut bytes = Vec::new();
                words.decode(0, token, &mut bytes);
                format!("{:?}", String::from_utf8_lossy(&bytes))
            });
            println!("{}", pieces.collect::<Vec<_>>().join(" "));
        }
        println!("{:?}\n", words.encode(text));
    }
    Ok(())
}
// ANCHOR_END: main
