//! Read a file of 64 MiB that the system has in memory already.
#[cfg(unix)]
use ch14::map::{Mapped, as_floats};
#[cfg(unix)]
use std::{fs, hint::black_box, io::Read};
#[cfg(unix)]
use tensor::testing::safetensors_file;
#[cfg(unix)]
use tensor::{Cpu, SafeTensors};

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use bench::{Summary, time_few};
    println!("version,bytes,{}", Summary::COLUMNS);
    let n: usize = 1 << 24;
    let data: Vec<u8> = (0..n)
        .flat_map(|i| ((i % 1000) as f32).to_le_bytes())
        .collect();
    let bytes = 4 * n;
    let sizes = format!(r#""shape":[{n}],"data_offsets":[0,{bytes}]"#);
    let header = format!(r#"{{"w":{{"dtype":"F32",{sizes}}}}}"#);
    // Spaces, so that the data starts at a multiple of 64
    let header = format!("{header:120}");
    let path = std::env::temp_dir().join("fearless-bench.bin");
    fs::write(&path, safetensors_file(&header, &data))?;
    drop(data);

    let cpu = Cpu::detect();
    let show = |name: &str, s: Summary| println!("{name},{bytes},{s}");
    // ANCHOR: versions
    let read = || fs::read(&path).unwrap();
    let copy = |bytes: &[u8]| {
        SafeTensors::parse(bytes).unwrap().tensor("w").unwrap()
    };
    let map = || {
        let file = fs::File::open(&path).unwrap();
        // SAFETY: this program has just written the file, and nobody
        // else knows it.
        unsafe { Mapped::new(&file).unwrap() }
    };
    show("read", time_few(15, || black_box(read())));
    let mut old = read();
    show(
        "read into old memory",
        time_few(15, || {
            let mut file = fs::File::open(&path).unwrap();
            file.read_exact(&mut old).unwrap();
        }),
    );
    show("read and copy", time_few(15, || copy(&read())));
    show("map", time_few(15, map));
    show(
        "map and look at all",
        time_few(15, || {
            let map = map();
            let numbers = as_floats(&map.bytes()[128..]).unwrap();
            cpu.dot(numbers, numbers).unwrap()
        }),
    );
    let tensor = copy(&read());
    let numbers = tensor.as_slice();
    show("look at all", time_few(15, || cpu.dot(numbers, numbers)));
    // ANCHOR_END: versions
    fs::remove_file(path)?;
    Ok(())
}

#[cfg(not(unix))]
fn main() {}
