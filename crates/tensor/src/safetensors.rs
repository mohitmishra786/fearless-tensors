//! The file format `safetensors`: the length of a header, the header as
//! JSON, and the bytes of all tensors.
#![forbid(unsafe_code)]

use crate::file::{floats, product};
use crate::half::{from_bf16, from_f16};
use crate::{FileError, Tensor};
use std::collections::BTreeMap;

#[non_exhaustive]
// ANCHOR: kind
/// The types of numbers that this library can read
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// 32 bits
    F32,
    /// An IEEE half
    F16,
    /// The upper half of an `f32`
    Bf16,
}
// ANCHOR_END: kind

// ANCHOR: file
/// A file whose header has been checked. Each tensor has as many bytes
/// as its shape needs, and no two of them share a byte.
#[derive(Debug)]
pub struct SafeTensors<'a> {
    tensors: BTreeMap<String, Entry>,
    data: &'a [u8],
}

#[derive(Debug)]
struct Entry {
    /// `None` for a type that this library does not know
    kind: Option<Kind>,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}
// ANCHOR_END: file

/// The longest header, as in the library of the format
const LONGEST: usize = 100_000_000;

impl<'a> SafeTensors<'a> {
    // ANCHOR: parse
    /// Read the header and check everything that it says.
    pub fn parse(file: &'a [u8]) -> Result<Self, FileError> {
        let found = file.len();
        let short = |needed| FileError::Length { needed, found };
        let (length, rest) =
            file.split_first_chunk::<8>().ok_or(short(8))?;
        let length = usize::try_from(u64::from_le_bytes(*length));
        let length = length.ok().filter(|&n| n <= LONGEST);
        let length = length.ok_or(FileError::TooLarge)?;
        let (header, data) =
            rest.split_at_checked(length).ok_or(short(8 + length))?;
        let tensors = Cursor { bytes: header, at: 0 }.header()?;
        check(&tensors, data.len())?;
        Ok(SafeTensors { tensors, data })
    }
    // ANCHOR_END: parse

    /// The names of all tensors, in the order of the alphabet
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// The shape of a tensor
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|entry| &entry.shape[..])
    }

    /// The type of its numbers, if the library knows it
    pub fn kind(&self, name: &str) -> Option<Kind> {
        self.tensors.get(name)?.kind
    }

    // ANCHOR: tensor
    /// Copy a tensor out of the file, as `f32`.
    pub fn tensor(&self, name: &str) -> Result<Tensor<f32>, FileError> {
        let wrong = |problem| tensor_error(name, problem);
        let entry = self.tensors.get(name);
        let entry = entry.ok_or(wrong("it is not in the file"))?;
        let bytes = &self.data[entry.start..entry.end];
        let halves = |value: fn(u16) -> f32| {
            let mut tensor = Tensor::zeros(&entry.shape)?;
            let (halves, _) = bytes.as_chunks::<2>();
            let all = tensor.as_mut_slice().iter_mut().zip(halves);
            all.for_each(|(to, x)| *to = value(u16::from_le_bytes(*x)));
            Ok(tensor)
        };
        match entry.kind {
            Some(Kind::F32) => floats(&entry.shape, bytes),
            Some(Kind::F16) => halves(from_f16),
            Some(Kind::Bf16) => halves(from_bf16),
            None => Err(wrong("numbers of an unknown type")),
        }
    }
    // ANCHOR_END: tensor
}

impl Entry {
    /// How many bytes the shape needs, if the type is known
    fn bytes(&self) -> Result<Option<usize>, FileError> {
        let size = match self.kind {
            Some(Kind::F32) => 4,
            Some(Kind::F16 | Kind::Bf16) => 2,
            None => return Ok(None),
        };
        let bytes = product(&self.shape)?.checked_mul(size);
        bytes.map(Some).ok_or(FileError::TooLarge)
    }
}

fn tensor_error(name: &str, problem: &'static str) -> FileError {
    FileError::Tensor { name: name.to_string(), problem }
}

// ANCHOR: check
/// Every tensor lies in the data, has the bytes that it needs, and
/// starts where the one before it ends.
fn check(
    tensors: &BTreeMap<String, Entry>,
    length: usize,
) -> Result<(), FileError> {
    let mut all: Vec<_> = tensors.iter().collect();
    all.sort_by_key(|(_, entry)| (entry.start, entry.end));
    let mut end = 0;
    for (name, entry) in all {
        let wrong = |problem| Err(tensor_error(name, problem));
        if entry.start > entry.end || entry.end > length {
            return wrong("its bytes are not in the file");
        }
        if entry.start < end {
            return wrong("its bytes overlap with another tensor");
        }
        if entry.start > end {
            return wrong("nobody owns the bytes before it");
        }
        if entry.bytes()?.is_some_and(|n| n != entry.end - end) {
            return wrong("its shape needs another number of bytes");
        }
        end = entry.end;
    }
    if end == length {
        return Ok(());
    }
    Err(FileError::Length { needed: end, found: length })
}
// ANCHOR_END: check

// ANCHOR: cursor
/// A position in the text of the header
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    /// The next byte that is no space
    fn peek(&mut self) -> Option<u8> {
        let space = |b: &&u8| b" \t\r\n".contains(b);
        let rest = self.bytes.get(self.at..)?;
        self.at += rest.iter().take_while(space).count();
        self.bytes.get(self.at).copied()
    }

    /// Go on if the next byte is `b`.
    fn eat(&mut self, b: u8) -> bool {
        let found = self.peek() == Some(b);
        self.at += usize::from(found);
        found
    }
    // ANCHOR_END: cursor

    fn error<T>(&self, expected: &'static str) -> Result<T, FileError> {
        Err(FileError::Syntax { at: 8 + self.at, expected })
    }

    fn expect(
        &mut self,
        b: u8,
        expected: &'static str,
    ) -> Result<(), FileError> {
        if self.eat(b) { Ok(()) } else { self.error(expected) }
    }

    // ANCHOR: list
    /// Items with commas between them, up to the byte `end`
    fn list(
        &mut self,
        end: u8,
        mut item: impl FnMut(&mut Self) -> Result<(), FileError>,
    ) -> Result<(), FileError> {
        if self.eat(end) {
            return Ok(());
        }
        loop {
            item(self)?;
            if self.eat(end) {
                return Ok(());
            }
            self.expect(b',', "a comma or the end of the list")?;
        }
    }
    // ANCHOR_END: list

    // ANCHOR: number
    /// An integer from 0 on, in decimal digits
    fn number(&mut self) -> Result<usize, FileError> {
        let Some(b'0'..=b'9') = self.peek() else {
            return self.error("a number");
        };
        let mut n = 0_usize;
        while let Some(digit @ b'0'..=b'9') = self.bytes.get(self.at) {
            let digit = usize::from(digit - b'0');
            let next = n.checked_mul(10);
            let next = next.and_then(|n| n.checked_add(digit));
            n = next.ok_or(FileError::TooLarge)?;
            self.at += 1;
        }
        Ok(n)
    }
    // ANCHOR_END: number

    // ANCHOR: string
    /// A string in quotes. Of the escapes, only `\"`, `\\` and `\/` are
    /// known. No name of a tensor needs more.
    fn string(&mut self) -> Result<String, FileError> {
        self.expect(b'"', "a string")?;
        let start = self.at;
        let mut text = Vec::new();
        loop {
            let byte = self.bytes.get(self.at).copied();
            self.at += 1;
            match byte {
                Some(b'"') => break,
                Some(b'\\') => match self.bytes.get(self.at) {
                    Some(&b @ (b'"' | b'\\' | b'/')) => {
                        text.push(b);
                        self.at += 1;
                    }
                    _ => return self.error("a known escape"),
                },
                Some(b) if b >= b' ' => text.push(b),
                _ => return self.error("the end of a string"),
            }
        }
        String::from_utf8(text).or_else(|_| {
            self.at = start;
            self.error("text in UTF-8")
        })
    }
    // ANCHOR_END: string

    // ANCHOR: header
    /// The whole header: a name and an entry for each tensor
    fn header(mut self) -> Result<BTreeMap<String, Entry>, FileError> {
        let mut tensors = BTreeMap::new();
        self.expect(b'{', "an object")?;
        self.list(b'}', |c| {
            let name = c.string()?;
            c.expect(b':', "a colon")?;
            c.expect(b'{', "an object")?;
            if name == "__metadata__" {
                return c.list(b'}', |c| {
                    c.string()?;
                    c.expect(b':', "a colon")?;
                    c.string().map(drop)
                });
            }
            let entry = c.entry()?;
            if tensors.contains_key(&name) {
                return Err(tensor_error(&name, "it is there twice"));
            }
            tensors.insert(name, entry);
            Ok(())
        })?;
        match self.peek() {
            None => Ok(tensors),
            Some(_) => self.error("nothing after the header"),
        }
    }
    // ANCHOR_END: header

    // ANCHOR: entry
    /// The type, the shape and the two offsets of a tensor
    fn entry(&mut self) -> Result<Entry, FileError> {
        let (mut kind, mut shape, mut offsets) = (None, None, None);
        self.list(b'}', |c| {
            let key = c.string()?;
            c.expect(b':', "a colon")?;
            let twice = match &key[..] {
                "dtype" => kind.replace(c.kind()?).is_some(),
                "shape" => shape.replace(c.numbers()?).is_some(),
                "data_offsets" => {
                    offsets.replace(c.numbers()?).is_some()
                }
                _ => return c.error("dtype, shape or data_offsets"),
            };
            if twice {
                return c.error("each key once");
            }
            Ok(())
        })?;
        let (Some(kind), Some(shape), Some(&[start, end])) =
            (kind, shape, offsets.as_deref())
        else {
            return self.error("dtype, shape and two data_offsets");
        };
        Ok(Entry { kind, shape, start, end })
    }
    // ANCHOR_END: entry

    fn kind(&mut self) -> Result<Option<Kind>, FileError> {
        Ok(match &self.string()?[..] {
            "F32" => Some(Kind::F32),
            "F16" => Some(Kind::F16),
            "BF16" => Some(Kind::Bf16),
            _ => None,
        })
    }

    fn numbers(&mut self) -> Result<Vec<usize>, FileError> {
        let mut numbers = Vec::new();
        self.expect(b'[', "a list")?;
        self.list(b']', |c| {
            numbers.push(c.number()?);
            Ok(())
        })?;
        Ok(numbers)
    }
}
