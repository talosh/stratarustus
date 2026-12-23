// Qwen4 BPE and special-token rules adapted from terminal/tools/strata_tokenizer.py
// at Strata commit 3f72fa282604d2405e00a73c928c5076bc0c0df0 (MIT).
use regex::Regex;
use serde::Deserialize;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io;
use std::ops::Range;
use std::path::Path;

const SPLIT: &str = r#"^(?:(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|(\s+))"#;

#[derive(Deserialize)]
struct Metadata {
    model: String,
    pre: String,
    vocab_size: usize,
    n_merges: usize,
    ignore_merges: bool,
    add_bos_token: bool,
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    decoded: Vec<Option<Vec<u8>>>,
    byte_chars: [char; 256],
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), (usize, u32)>,
    special: Regex,
    protect: Regex,
    split: Regex,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn literals(mut tokens: Vec<&str>) -> Regex {
    tokens.sort_unstable_by_key(|text| Reverse(text.len()));
    Regex::new(
        &tokens
            .into_iter()
            .map(regex::escape)
            .collect::<Vec<_>>()
            .join("|"),
    )
    .expect("escaped tokenizer literals")
}

impl Tokenizer {
    pub fn load(dir: &Path) -> io::Result<Self> {
        fn read<T: serde::de::DeserializeOwned>(dir: &Path, name: &str) -> io::Result<T> {
            serde_json::from_slice(&fs::read(dir.join(name))?)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, format!("{name}: {err}")))
        }
        let metadata: Metadata = read(dir, "tokenizer.json")?;
        let vocab: HashMap<String, u32> = read(dir, "vocab.json")?;
        let types: Vec<u8> = read(dir, "token_type.json")?;
        if metadata.model != "gpt2"
            || !matches!(metadata.pre.as_str(), "qwen4" | "qwen35") // the pack says qwen35 + ignore_merges; llama.cpp's name for it is qwen4
            || !metadata.ignore_merges
            || metadata.add_bos_token
            || metadata.vocab_size > crate::VOCAB_SIZE as usize // the engine pads the vocabulary (248320); the pack holds the real 248077
            || vocab.len() != metadata.vocab_size
            || types.len() != vocab.len()
        {
            return Err(invalid("expected a Qwen4 vocabulary and token types"));
        }
        for (token, id) in [
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|endoftext|>", 248044),
            ("<think>", 248068),
            ("</think>", 248069),
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
        ] {
            if vocab.get(token) != Some(&id) || !matches!(types[id as usize], 3 | 4) {
                return Err(invalid("unexpected Qwen4 special token layout"));
            }
        }
        let mut extra = 256;
        let byte_chars = std::array::from_fn(|byte| match byte {
            33..=126 | 161..=172 | 174..=255 => char::from_u32(byte as u32).unwrap(),
            _ => {
                let character = char::from_u32(extra).unwrap();
                extra += 1;
                character
            }
        });
        let mut byte_ids = [0; 256];
        let mut inverse = HashMap::new();
        for (byte, character) in byte_chars.iter().enumerate() {
            inverse.insert(*character, byte as u8);
            byte_ids[byte] = *vocab
                .get(&character.to_string())
                .ok_or_else(|| invalid("missing byte token"))?;
        }

        let mut decoded = vec![None; vocab.len()];
        let mut seen = vec![false; vocab.len()];
        let mut special = Vec::new();
        let mut protect = vec![
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ];
        for (token, &id) in &vocab {
            let id = id as usize;
            if id >= types.len() || std::mem::replace(&mut seen[id], true) || token.is_empty() {
                return Err(invalid("invalid vocabulary ID or empty token"));
            }
            decoded[id] = if matches!(types[id], 3 | 4) {
                special.push(token.as_str());
                if types[id] == 3 {
                    protect.push(token);
                }
                Some(token.as_bytes().to_vec())
            } else {
                token
                    .chars()
                    .map(|character| inverse.get(&character).copied())
                    .collect()
            };
        }
        let special = literals(special);
        let protect = literals(protect);
        let mut merges = HashMap::with_capacity(metadata.n_merges);
        for (rank, line) in fs::read_to_string(dir.join("merges.txt"))?
            .lines()
            .enumerate()
        {
            let (left, right) = line
                .split_once(' ')
                .ok_or_else(|| invalid("invalid merge pair"))?;
            let left_id = vocab
                .get(left)
                .ok_or_else(|| invalid("unknown left merge token"))?;
            let right_id = vocab
                .get(right)
                .ok_or_else(|| invalid("unknown right merge token"))?;
            let merged = vocab
                .get(&format!("{left}{right}"))
                .ok_or_else(|| invalid("unknown merged token"))?;
            if merges
                .insert((*left_id, *right_id), (rank, *merged))
                .is_some()
            {
                return Err(invalid("duplicate merge pair"));
            }
        }
        if merges.len() != metadata.n_merges {
            return Err(invalid("unexpected merge count"));
        }
        Ok(Self {
            vocab,
            decoded,
            byte_chars,
            byte_ids,
            merges,
            special,
            protect,
            split: Regex::new(SPLIT).unwrap(),
        })
    }

    /// The id of a token by its text (the template's own special tokens, e.g. `<|image_pad|>`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn protected<'a>(&'a self, text: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
        self.protect.find_iter(text).map(|m| m.range())
    }

    pub fn encode(&self, text: &str, plain: &[Range<usize>]) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut position = 0;
        let mut spans = plain.iter().peekable();
        for special in self.special.find_iter(text) {
            while spans.peek().is_some_and(|span| span.end <= special.start()) {
                spans.next();
            }
            if spans
                .peek()
                .is_some_and(|span| span.contains(&special.start()))
            {
                continue;
            }
            self.encode_plain(&text[position..special.start()], &mut ids);
            ids.push(self.vocab[special.as_str()]);
            position = special.end();
        }
        self.encode_plain(&text[position..], &mut ids);
        ids
    }

    fn encode_plain(&self, mut text: &str, ids: &mut Vec<u32>) {
        while !text.is_empty() {
            let piece = self
                .split
                .captures(text)
                .expect("Qwen4 pattern covers all text");
            let mut end = piece.get(0).unwrap().end();
            // Implement \s+(?!\S) before the final \s+ alternative.
            if piece.get(1).is_some() && end < text.len() {
                let last = text[..end].char_indices().next_back().unwrap().0;
                if last != 0 {
                    end = last;
                }
            }
            let word = &text[..end];
            let mapped: String = word
                .bytes()
                .map(|byte| self.byte_chars[byte as usize])
                .collect();
            if let Some(id) = self.vocab.get(&mapped) {
                ids.push(*id);
            } else {
                self.bpe(word, ids);
            }
            text = &text[end..];
        }
    }

    fn bpe(&self, piece: &str, ids: &mut Vec<u32>) {
        let mut symbols: Vec<_> = piece
            .bytes()
            .map(|byte| self.byte_ids[byte as usize])
            .collect();
        let end = symbols.len();
        let mut next: Vec<_> = (1..=end).collect();
        let mut prev: Vec<_> = (0..end).map(|i| i.checked_sub(1).unwrap_or(end)).collect();
        let mut queue = BinaryHeap::new();
        let offer = |queue: &mut BinaryHeap<_>, left: usize, symbols: &[u32], next: &[usize]| {
            let right = next[left];
            if right != end {
                let pair = (symbols[left], symbols[right]);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    queue.push(Reverse((rank, left, right, pair, merged)));
                }
            }
        };
        for left in 0..end {
            offer(&mut queue, left, &symbols, &next);
        }
        while let Some(Reverse((_, left, right, pair, merged))) = queue.pop() {
            if next[left] != right || (symbols[left], symbols[right]) != pair {
                continue;
            }
            symbols[left] = merged;
            next[left] = next[right];
            next[right] = end;
            if next[left] != end {
                prev[next[left]] = left;
            }
            offer(&mut queue, left, &symbols, &next);
            if prev[left] != end {
                offer(&mut queue, prev[left], &symbols, &next);
            }
        }
        let mut position = 0;
        while position != end {
            ids.push(symbols[position]);
            position = next[position];
        }
    }

    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.decoded.get(id as usize)?.as_deref()
    }
}
