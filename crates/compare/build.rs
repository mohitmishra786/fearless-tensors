//! Builds the C library of *Tensor Programming in C*, if it is wanted.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=TENSOR_C");
    #[cfg(feature = "c")]
    build();
}

#[cfg(feature = "c")]
fn build() {
    let dir = std::env::var("TENSOR_C").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/tensor-c")
            .to_string()
    });
    let common = format!("{dir}/code/common");
    let missing = "run tools/fetch-c-library.sh first";
    let files = std::fs::read_dir(&common).expect(missing);
    let files: Vec<_> = files
        .map(|file| file.expect(missing).path())
        .filter(|path| path.extension().is_some_and(|e| e == "c"))
        .collect();
    // The options of its Makefile
    cc::Build::new()
        .files(files)
        .include(&common)
        .std("c17")
        .opt_level(3)
        .flag("-ffp-contract=off")
        .flag("-fopenmp")
        .define("_POSIX_C_SOURCE", "200809L")
        .define("_DEFAULT_SOURCE", None)
        .compile("tensor_c");
    println!("cargo::rustc-link-lib=gomp");
    println!("cargo::rustc-link-lib=m");
    println!("cargo::rerun-if-changed={common}");
}
