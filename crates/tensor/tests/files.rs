//! Files that are right, and many that are not.

use tensor::testing::{Rng, llama_file, safetensors_file};
use tensor::{FileError, Kind, SafeTensors, TensorError, llama};

/// dim 4, hidden 6, 2 layers, 2 heads, 1 head for keys, 5 words, 3
/// positions
const HEADER: [i32; 7] = [4, 6, 2, 2, 1, 5, 3];

/// The numbers after such a header, if the scores use the words
const WEIGHTS: usize = 5 * 4
    + 2 * 4
    + 2 * (16 + 8 + 8 + 16)
    + 2 * 4
    + 2 * 3 * 24
    + 4
    + 2 * 3;

#[test]
fn every_weight_is_in_its_place() {
    let file = llama_file(HEADER, WEIGHTS);
    let (config, w) = llama::load(&file).unwrap();
    assert_eq!((config.dim, config.words), (4, 5));
    assert!(config.shared && w.scores.is_none());
    assert_eq!(config.head(), 2);
    assert_eq!(w.embedding[[4, 3]], 19.0);
    assert_eq!(w.attention_norm[[0, 0]], 20.0);
    let [q, k, v, o] = &w.attention;
    assert_eq!(q[[1, 0, 0]], 44.0);
    assert_eq!(k.shape(), [2, 2, 4]);
    assert_eq!((k[[0, 0, 0]], v[[0, 0, 0]]), (60.0, 76.0));
    assert_eq!(o[[1, 3, 3]], 123.0);
    assert_eq!(w.hidden_norm[[0, 0]], 124.0);
    let [w1, w2, w3] = &w.hidden;
    assert_eq!(w1.shape(), [2, 6, 4]);
    assert_eq!(w2.shape(), [2, 4, 6]);
    assert_eq!(w3[[1, 5, 3]], 275.0);
    assert_eq!(w.last_norm[[0]], 276.0);
}

#[test]
fn scores_of_their_own() {
    let mut header = HEADER;
    header[5] = -5;
    let file = llama_file(header, WEIGHTS + 20);
    let (config, w) = llama::load(&file).unwrap();
    assert!(!config.shared);
    assert_eq!(w.scores.unwrap()[[0, 0]], WEIGHTS as f32);
}

// ANCHOR: wrong_headers
#[test]
fn wrong_headers_have_names() {
    let load = |change: usize, to: i32| {
        let mut header = HEADER;
        header[change] = to;
        llama::load(&llama_file(header, WEIGHTS)).err().unwrap()
    };
    let field = |name, value| FileError::Field { name, value };
    assert_eq!(load(0, 0), field("dim", 0));
    assert_eq!(load(2, -2), field("n_layers", -2));
    assert_eq!(load(3, 3), field("n_heads", 3));
    assert_eq!(load(4, 4), field("n_kv_heads", 4));
    assert_eq!(load(5, 0), field("vocab_size", 0));
    let found = 4 * (7 + WEIGHTS);
    let needed = found + 4 * 4;
    assert_eq!(load(5, 6), FileError::Length { needed, found });
    for i in 0..7 {
        load(i, i32::MIN);
        load(i, i32::MAX);
    }
}
// ANCHOR_END: wrong_headers

#[test]
fn sizes_that_do_not_fit() {
    let max = i32::MAX;
    let file = llama_file([max - 1, max, max, 1, 1, max, max], 0);
    assert_eq!(llama::load(&file).err(), Some(FileError::TooLarge));
}

// ANCHOR: cut
/// No file that ends too early or too late is accepted.
#[test]
fn every_other_length_is_refused() {
    let file = llama_file(HEADER, WEIGHTS + 2);
    let right = file.len() - 8;
    let step = if cfg!(miri) { 41 } else { 1 };
    for n in (0..=file.len()).step_by(step).chain([right]) {
        let result = llama::load(&file[..n]);
        assert_eq!(result.is_ok(), n == right, "{n}");
    }
}
// ANCHOR_END: cut

const JSON: &str = r#"{"__metadata__":{"format":"pt"},
"b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},
"a":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},
"c":{"dtype":"I64","shape":[],"data_offsets":[12,20]},
"none":{"dtype":"BF16","shape":[0,3],"data_offsets":[20,20]}}  "#;

fn data() -> Vec<u8> {
    let mut data = [1.5_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()];
    data.reverse();
    let mut data = data.concat();
    data.extend([0x00, 0x3c, 0x00, 0xc0]); // 1.0 and -2.0
    data.extend([0; 8]);
    data
}

#[test]
fn a_right_file() {
    let file = safetensors_file(JSON, &data());
    let tensors = SafeTensors::parse(&file).unwrap();
    let names: Vec<_> = tensors.names().collect();
    assert_eq!(names, ["a", "b", "c", "none"]);
    assert_eq!(tensors.shape("a"), Some(&[1, 2][..]));
    assert_eq!(tensors.shape("d"), None);
    assert_eq!(tensors.kind("b"), Some(Kind::F16));
    let a = tensors.tensor("a").unwrap();
    assert_eq!(a.as_slice(), [-2.0, 1.5]);
    let b = tensors.tensor("b").unwrap();
    assert_eq!(b.as_slice(), [1.0, -2.0]);
    assert_eq!(tensors.tensor("none").unwrap().shape(), [0, 3]);
    let error = tensors.tensor("c").err().unwrap().to_string();
    assert_eq!(error, r#"tensor "c": numbers of an unknown type"#);
    assert!(tensors.tensor("d").is_err());
}

// ANCHOR: one_change
/// The right header with one change
#[test]
fn one_change_is_enough() {
    let cases = [
        ("[8,12]", "[7,12]", r#"tensor "b": its bytes overlap"#),
        ("[8,12]", "[9,12]", r#"tensor "b": nobody owns"#),
        ("[8,12]", "[12,8]", r#"tensor "b": its bytes are not"#),
        ("[12,20]", "[12,21]", r#"tensor "c": its bytes are not"#),
        ("[1,2]", "[1,3]", r#"tensor "a": its shape needs"#),
        ("[1,2]", "[1,-2]", "byte 126: expected a number"),
        ("[1,2]", "[1,2", "byte 128: expected a number"),
        ("\"b\"", "\"a\"", r#"tensor "a": it is there twice"#),
        ("}}  ", "}} x", "byte 269: expected nothing after"),
        ("}}  ", "}   ", "byte 270: expected a comma"),
        ("\"F16\"", "16", "expected a string"),
        ("shape", "form", "expected dtype, shape or"),
        ("[2],", "[2],\"shape\":[2],", "expected each key once"),
        ("\"pt\"", "\"\\n\"", "expected a known escape"),
        ("[2]", "[99999999999999999999]", "a size does not fit"),
        ("[2]", "[9999999999,9999999999]", "a size does not fit"),
    ];
    for (from, to, expected) in cases {
        assert!(JSON.contains(from));
        let file = safetensors_file(&JSON.replace(from, to), &data());
        let error = SafeTensors::parse(&file).err().unwrap();
        let text = error.to_string();
        assert!(text.contains(expected), "{to}: {text}");
    }
}
// ANCHOR_END: one_change

#[test]
fn five_dimensions_are_an_error() {
    let json = r#"{"a":{"dtype":"F32","shape":[1,1,1,1,1],
        "data_offsets":[0,4]}}"#;
    let file = safetensors_file(json, &[0; 4]);
    let tensors = SafeTensors::parse(&file).unwrap();
    let error = tensors.tensor("a").err();
    let expected = FileError::Memory(TensorError::Dimensions(5));
    assert_eq!(error, Some(expected));
}

// ANCHOR: random_changes
/// Change a few bytes of a right file. Whatever happens, it has to be a
/// result and not a panic.
#[test]
fn random_changes_do_not_panic() {
    let mut rng = Rng::new(11);
    let files =
        [llama_file(HEADER, WEIGHTS), safetensors_file(JSON, &data())];
    let count = if cfg!(miri) { 20 } else { 20_000 };
    let interesting = b"\0\x01\x7f\x80\xff\"\\{}[],:0919";
    for n in 0..count {
        let mut file = files[n % 2].clone();
        for _ in 0..1 + rng.below(4) {
            let at = rng.below(file.len().min(300));
            file[at] = interesting[rng.below(interesting.len())];
        }
        file.truncate(file.len() - rng.below(2) * rng.below(9));
        let _ = llama::load(&file);
        if let Ok(tensors) = SafeTensors::parse(&file) {
            for name in tensors.names() {
                let _ = tensors.tensor(name);
            }
        }
    }
}
// ANCHOR_END: random_changes
