//! BERT WordPiece tokenizer (uncased), following HF transformers' `BertTokenizer`
//! (`models/bert/tokenization_bert.py`: BasicTokenizer + WordpieceTokenizer, do_lower_case=True,
//! tokenize_chinese_chars=True, strip_accents following lower-casing).
//!
//! The vocabulary comes from the GGUF (`tokenizer.ggml.tokens`). llama.cpp's converter rewrites
//! WordPiece pieces: a word-initial piece `x` is stored as `▁x` and a continuation `##x` as `x`.
//! We map them back, so lookups use the original WordPiece convention.
use crate::unicode_tables::{CONTROL, PUNCT, STRIP, WHITESPACE};
use std::collections::HashMap;

pub struct Tokenizer {
    /// word-initial pieces
    start: HashMap<String, u32>,
    /// continuation pieces (stored without the `##`)
    cont: HashMap<String, u32>,
    pub cls: u32,
    pub sep: u32,
    pub unk: u32,
    strip: HashMap<u32, &'static str>,
}

const MAX_WORD_CHARS: usize = 100;

fn in_ranges(t: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    t.binary_search_by(|&(a, b)| {
        if b < c {
            std::cmp::Ordering::Less
        } else if a > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

fn is_chinese(c: char) -> bool {
    let c = c as u32;
    (0x4E00..=0x9FFF).contains(&c)
        || (0x3400..=0x4DBF).contains(&c)
        || (0x20000..=0x2A6DF).contains(&c)
        || (0x2A700..=0x2B73F).contains(&c)
        || (0x2B740..=0x2B81F).contains(&c)
        || (0x2B820..=0x2CEAF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0x2F800..=0x2FA1F).contains(&c)
}

impl Tokenizer {
    pub fn new(tokens: &[String], cls: u32, sep: u32, unk: u32) -> Self {
        let mut start = HashMap::with_capacity(tokens.len());
        let mut cont = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            let i = i as u32;
            if let Some(w) = t.strip_prefix('\u{2581}') {
                start.entry(w.to_string()).or_insert(i);
            } else if t.starts_with('[') && t.ends_with(']') {
                // special / unused tokens keep their literal form; never produced from text
                start.entry(t.clone()).or_insert(i);
            } else {
                cont.entry(t.clone()).or_insert(i);
            }
        }
        let strip = STRIP.iter().map(|&(c, s)| (c, s)).collect();
        Tokenizer { start, cont, cls, sep, unk, strip }
    }

    /// Lower-case, strip accents (NFD, drop Mn) for one whitespace-delimited token.
    fn lower_strip(&self, tok: &str, out: &mut String) {
        for c in tok.to_lowercase().chars() {
            let cp = c as u32;
            if (0xAC00..=0xD7A3).contains(&cp) {
                // Hangul syllable: canonical decomposition into jamo (none are Mn)
                let s = cp - 0xAC00;
                out.push(char::from_u32(0x1100 + s / 588).unwrap());
                out.push(char::from_u32(0x1161 + (s % 588) / 28).unwrap());
                if s % 28 != 0 {
                    out.push(char::from_u32(0x11A7 + s % 28).unwrap());
                }
            } else if let Some(r) = self.strip.get(&cp) {
                out.push_str(r);
            } else {
                out.push(c);
            }
        }
    }

    /// BasicTokenizer: the list of words (punctuation split off, CJK chars separate).
    pub fn basic(&self, text: &str) -> Vec<String> {
        // _clean_text + _tokenize_chinese_chars
        let mut clean = String::with_capacity(text.len() + 8);
        for c in text.chars() {
            let cp = c as u32;
            if cp == 0 || cp == 0xFFFD || in_ranges(CONTROL, c) {
                continue;
            }
            if in_ranges(WHITESPACE, c) {
                clean.push(' ');
            } else if is_chinese(c) {
                clean.push(' ');
                clean.push(c);
                clean.push(' ');
            } else {
                clean.push(c);
            }
        }
        let mut words = Vec::new();
        let mut norm = String::new();
        for tok in clean.split_whitespace() {
            norm.clear();
            self.lower_strip(tok, &mut norm);
            // _run_split_on_punc
            let mut cur = String::new();
            for c in norm.chars() {
                if in_ranges(PUNCT, c) {
                    if !cur.is_empty() {
                        words.push(std::mem::take(&mut cur));
                    }
                    words.push(c.to_string());
                } else {
                    cur.push(c);
                }
            }
            if !cur.is_empty() {
                words.push(cur);
            }
        }
        // whitespace_tokenize(" ".join(split_tokens)): pieces that are now pure whitespace vanish
        words.retain(|w| !w.chars().all(char::is_whitespace));
        words
    }

    /// WordpieceTokenizer for one word: greedy longest match first.
    fn wordpiece(&self, word: &str, out: &mut Vec<u32>) {
        let chars: Vec<(usize, char)> = word.char_indices().collect();
        if chars.len() > MAX_WORD_CHARS {
            out.push(self.unk);
            return;
        }
        let mark = out.len();
        let mut s = 0;
        while s < chars.len() {
            let b0 = chars[s].0;
            let mut e = chars.len();
            let mut hit = None;
            while e > s {
                let b1 = if e == chars.len() { word.len() } else { chars[e].0 };
                let piece = &word[b0..b1];
                let id = if s == 0 { self.start.get(piece) } else { self.cont.get(piece) };
                if let Some(&id) = id {
                    hit = Some(id);
                    break;
                }
                e -= 1;
            }
            match hit {
                Some(id) => {
                    out.push(id);
                    s = e;
                }
                None => {
                    out.truncate(mark);
                    out.push(self.unk);
                    return;
                }
            }
        }
    }

    /// Token ids without [CLS]/[SEP].
    pub fn encode_words(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for w in self.basic(text) {
            self.wordpiece(&w, &mut ids);
        }
        ids
    }

    /// `[CLS] ids [SEP]`, at most `max_len` ids in all. Returns (ids, truncated).
    pub fn encode(&self, text: &str, max_len: usize) -> (Vec<u32>, bool) {
        let mut body = self.encode_words(text);
        let room = max_len.saturating_sub(2);
        let truncated = body.len() > room;
        body.truncate(room);
        let mut ids = Vec::with_capacity(body.len() + 2);
        ids.push(self.cls);
        ids.extend(body);
        ids.push(self.sep);
        (ids, truncated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tk() -> Tokenizer {
        let v = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "▁hello", "▁world", "▁un", "aff", "able", "▁,", "▁!", "▁cafe",
            "▁的", "▁a", "▁naive", "▁'", "▁s", "▁don", "▁t",
        ];
        let v: Vec<String> = v.iter().map(|s| s.to_string()).collect();
        Tokenizer::new(&v, 2, 3, 1)
    }

    #[test]
    fn basic_rules() {
        let t = tk();
        assert_eq!(t.basic("Hello,  WORLD!"), ["hello", ",", "world", "!"]);
        assert_eq!(t.basic("Café naïve"), ["cafe", "naive"]);
        assert_eq!(t.basic("a的b"), ["a", "的", "b"]);
        assert_eq!(t.basic("don't\u{0}\u{7}"), ["don", "'", "t"]);
        assert_eq!(t.basic("x\u{00A0}y\u{2003}z\tq"), ["x", "y", "z", "q"]);
        assert!(t.basic(" \u{200B} ").iter().all(|w| !w.is_empty()));
    }

    /// HF's `_is_control` is `cat.startswith("C")`: private-use (Co) and unassigned (Cn) characters are dropped, not sent to WordPiece as [UNK]
    #[test]
    fn private_use_and_unassigned_are_dropped() {
        let t = tk();
        assert_eq!(t.basic("hel\u{E000}lo"), ["hello"]);
        assert_eq!(t.basic("hello\u{F0001}world"), ["helloworld"]);
        assert_eq!(t.basic("a\u{0378}b"), ["ab"]); // unassigned in Unicode 15
        assert_eq!(t.encode("\u{E000}", 512).0, [2, 3]); // nothing left but the specials
        assert_eq!(t.encode("hello \u{E000} world", 512).0, [2, 4, 5, 3]);
    }

    #[test]
    fn wordpiece_greedy() {
        let t = tk();
        assert_eq!(t.encode_words("unaffable"), [6, 7, 8]);
        assert_eq!(t.encode_words("unaffablex hello"), [1, 4]);
        assert_eq!(t.encode("Hello, world!", 512).0, [2, 4, 9, 5, 10, 3]);
        let (ids, tr) = t.encode("hello hello hello hello", 4);
        assert_eq!((ids, tr), (vec![2, 4, 4, 3], true));
        assert_eq!(t.encode_words(&"a".repeat(101)), [1]);
    }
}
