// Qwen4 BPE and special-token rules adapted from terminal/tools/strata_tokenizer.py
// at Strata commit 3f72fa282604d2405e00a73c928c5076bc0c0df0 (MIT).
use regex::Regex;
use serde::Deserialize;
use std::sync::Arc;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io;
use std::ops::Range;
use std::path::Path;

const SPLIT: &str = r#"^(?:(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|(\s+))"#;

// Tekken v15's `config.pattern` (terminal/tools/strata_tokenizer.py `NEMOCHONK_PATTERN` at Strata commit 915679620f48630d9b3c30bd37e06695784cc3a6, MIT) without its two
// lookaheads: `encode_plain` does those (group "s": `\s+(?!\S)`, group "n": digits in threes from the right).
const SPLIT_NEMO: &str = r"^(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|(?P<n>\p{N}+)| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|(?P<s>\s+))";

#[derive(Deserialize)]
struct Metadata {
    model: String,
    pre: String,
    vocab_size: usize,
    n_merges: usize,
    #[serde(default)]
    ignore_merges: bool,
    add_bos_token: bool,
}

pub struct Tokenizer {
    /// NemoChonk's (Mistral's Tekken v15); else Qwen4's
    pub nemo: bool,
    /// the pack's own chat template, for `/props` (NemoChonk's; Qwen4's is built in)
    pub template: Option<String>,
    /// the longest special token's text: the margin of the incremental encoder
    max_special_len: usize,
    /// kept prompts of recent conversations (`encode_prompt`)
    prompts: std::sync::Mutex<Vec<std::sync::Arc<Kept>>>,
    vocab: HashMap<String, u32>,
    decoded: Vec<Option<Vec<u8>>>,
    byte_chars: [char; 256],
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), (usize, u32)>,
    special: Literals,
    protect: Literals,
    split: Regex,
}

/// one kept prompt: its text, plain spans, ids, and the special-match ends with the id counts there
pub struct Kept {
    text: String,
    plain: Vec<Range<usize>>,
    ids: Vec<u32>,
    ends: Vec<usize>,
    counts: Vec<usize>,
}

const PROMPTS_KEPT: usize = 4;

/// The first position below `limit` where the `plain` spans of two texts differ (a position inside a span in one and not in the other), or `limit`.
fn plain_agree_until(a: &[Range<usize>], b: &[Range<usize>], limit: usize) -> usize {
    let clip = |s: &[Range<usize>]| -> Vec<Range<usize>> { s.iter().filter(|r| r.start < limit && r.end > r.start).map(|r| r.start..r.end.min(limit)).collect() };
    let (ca, cb) = (clip(a), clip(b));
    for (x, y) in ca.iter().zip(&cb) {
        if x != y {
            return if x.start != y.start { x.start.min(y.start) } else { x.end.min(y.end) };
        }
    }
    if ca.len() != cb.len() {
        let longer = if ca.len() > cb.len() { &ca } else { &cb };
        return longer[ca.len().min(cb.len())].start;
    }
    limit
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// A set of literal strings, found in a text as the `regex` crate finds `a|b|c` with the longest first: the leftmost match, and at one start the
/// longest literal; matches do not overlap. The regex crate here has no fast paths (they use AVX2, which a Westmere has not): it read the
/// text at about 25 MB/s, so a 300 KB prompt cost 12 ms every turn. This one looks at each byte that can start a literal.
pub struct Literals {
    /// every literal, longest first
    tokens: Vec<Vec<u8>>,
    /// whether a byte starts a literal
    starts: [bool; 256],
}

impl Literals {
    pub fn new(mut tokens: Vec<&str>) -> Self {
        tokens.sort_unstable_by_key(|text| Reverse(text.len()));
        let mut starts = [false; 256];
        for token in &tokens {
            starts[token.as_bytes()[0] as usize] = true;
        }
        Literals { tokens: tokens.into_iter().map(|t| t.as_bytes().to_vec()).collect(), starts }
    }

    pub fn find_iter<'a>(&'a self, text: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
        let bytes = text.as_bytes();
        let mut at = 0;
        std::iter::from_fn(move || {
            while at < bytes.len() {
                if self.starts[bytes[at] as usize] {
                    let rest = &bytes[at..];
                    if let Some(token) = self.tokens.iter().find(|t| rest.starts_with(t)) {
                        let found = at..at + token.len();
                        at = found.end;
                        return Some(found);
                    }
                }
                at += 1;
            }
            None
        })
    }
}

#[cfg(test)]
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
        let nemo = metadata.pre == "nemochonk";
        if metadata.model != "gpt2"
            || !nemo && !matches!(metadata.pre.as_str(), "qwen4" | "qwen35") // the pack says qwen35 + ignore_merges; llama.cpp's name for it is qwen4
            || metadata.ignore_merges == nemo
            || metadata.add_bos_token
            || metadata.vocab_size > if nemo { crate::nemo::VOCAB } else { 248320 } as usize // the engine pads the vocabulary (248320); the pack holds the real 248077
            || vocab.len() != metadata.vocab_size
            || types.len() != vocab.len()
        {
            return Err(invalid("expected a Qwen4 or NemoChonk vocabulary and token types"));
        }
        let qwen = [
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|endoftext|>", 248044),
            ("<think>", 248068),
            ("</think>", 248069),
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
        ];
        let mistral = [("<s>", 1), ("</s>", 2), ("[INST]", 3), ("[TOOL_CALLS]", 9), ("[ARGS]", 32), ("[THINK]", 34), ("[/THINK]", 35)];
        for (token, id) in if nemo { mistral } else { qwen } {
            if vocab.get(token) != Some(&id) || !matches!(types[id as usize], 3 | 4) {
                return Err(invalid("unexpected special token layout"));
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
        let mut protect = if nemo { vec![] } else { vec![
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
        ] };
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
        let max_special_len = special.iter().map(|t| t.len()).max().unwrap_or(1);
        let special = Literals::new(special);
        let protect = Literals::new(protect);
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
            nemo,
            template: if nemo { fs::read_to_string(dir.join("chat_template.jinja")).ok() } else { None },
            max_special_len,
            prompts: std::sync::Mutex::new(Vec::new()),
            vocab,
            decoded,
            byte_chars,
            byte_ids,
            merges,
            special,
            protect,
            split: Regex::new(if nemo { SPLIT_NEMO } else { SPLIT }).unwrap(),
        })
    }

    /// The id of a token by its text (the template's own special tokens, e.g. `<|image_pad|>`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn protected<'a>(&'a self, text: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
        self.protect.find_iter(text)
    }

    pub fn encode(&self, text: &str, plain: &[Range<usize>]) -> Vec<u32> {
        self.encode_marked(text, plain).0
    }

    /// `encode`, and where the scan can start afresh: for each special token taken, (the end of its match in `text`, the ids so far).
    pub fn encode_marked(&self, text: &str, plain: &[Range<usize>]) -> (Vec<u32>, Vec<(usize, usize)>) {
        let mut ids = Vec::new();
        let mut marks = Vec::new();
        let mut position = 0;
        let mut spans = plain.iter().peekable();
        for special in self.special.find_iter(text) {
            while spans.peek().is_some_and(|span| span.end <= special.start) {
                spans.next();
            }
            if spans
                .peek()
                .is_some_and(|span| span.contains(&special.start))
            {
                continue;
            }
            self.encode_plain(&text[position..special.start], &mut ids);
            ids.push(self.vocab[&text[special.clone()]]);
            position = special.end;
            marks.push((position, ids.len()));
        }
        self.encode_plain(&text[position..], &mut ids);
        (ids, marks)
    }

    /// `encode` for chat prompts, reusing the ids of an earlier prompt (Python `strata_tokenizer.PromptEncoder`, #567).
    ///
    /// A chat client sends the whole conversation every turn, and turn n+1's rendered prompt starts with most of turn n's. Encoding splits the text at
    /// special-token matches and BPE-encodes each stretch between two matches on its own: nothing crosses a match. Whether a match is taken at q depends
    /// only on text[q .. q + max_special_len] and on whether q is inside a `plain` span. So when two texts agree up to L and their plain spans agree
    /// below L, every decision before a match end c with c + max_special_len - 1 <= L is the same, and encode(new) == ids_old[..ids at c] + encode(new[c..])
    /// (the spans shifted by c). A few recent prompts are kept, one per conversation (a prompt replaces the one it reuses for more than half), so a
    /// second client does not evict the first. `store = false` reads the kept prompts without writing one.
    pub fn encode_prompt(&self, text: &str, plain: &[Range<usize>], store: bool) -> Vec<u32> {
        let entries: Vec<Arc<Kept>> = self.prompts.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let margin = self.max_special_len.saturating_sub(1);
        let mut best: Option<(Arc<Kept>, usize)> = None;
        for e in &entries {
            let lcp = e.text.as_bytes().iter().zip(text.as_bytes()).take_while(|(a, b)| a == b).count();
            let same = plain_agree_until(&e.plain, plain, lcp);
            let Some(limit) = same.checked_sub(margin) else { continue };
            let k = e.ends.partition_point(|&c| c <= limit);
            if k > 0 && best.as_ref().is_none_or(|(b, bk)| e.ends[k - 1] > b.ends[*bk]) {
                best = Some((e.clone(), k - 1));
            }
        }
        let (ids, ends, counts) = match &best {
            None => {
                let (ids, marks) = self.encode_marked(text, plain);
                let (ends, counts) = marks.into_iter().unzip();
                (ids, ends, counts)
            }
            Some((src, k)) => {
                let (c, n) = (src.ends[*k], src.counts[*k]);
                let rest: Vec<Range<usize>> = plain.iter().filter(|r| r.end > c).map(|r| r.start.saturating_sub(c)..r.end - c).collect();
                let (tail, marks) = self.encode_marked(&text[c..], &rest);
                let mut ids = Vec::with_capacity(n + tail.len());
                ids.extend_from_slice(&src.ids[..n]);
                ids.extend_from_slice(&tail);
                let mut ends: Vec<usize> = src.ends[..=*k].to_vec();
                let mut counts: Vec<usize> = src.counts[..=*k].to_vec();
                ends.extend(marks.iter().map(|m| c + m.0));
                counts.extend(marks.iter().map(|m| n + m.1));
                (ids, ends, counts)
            }
        };
        if !store {
            return ids;
        }
        // every rendered prompt starts with the template's header, so sharing a special boundary does not make two prompts one conversation:
        // only the entry whose text is mostly reused is replaced
        let old = best.as_ref().filter(|(src, k)| 2 * src.ends[*k] > src.text.len()).map(|(src, _)| src.clone());
        let kept = Arc::new(Kept { text: text.to_string(), plain: plain.to_vec(), ids: ids.clone(), ends, counts });
        let mut guard = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = vec![kept];
        next.extend(guard.iter().filter(|e| old.as_ref().is_none_or(|o| !Arc::ptr_eq(e, o))).take(PROMPTS_KEPT - 1).cloned());
        *guard = next;
        ids
    }

    /// A prompt the server refused (over the context) is not kept: the client cannot resend it unchanged.
    pub fn forget_prompt(&self, ids: &[u32]) {
        self.prompts.lock().unwrap_or_else(|e| e.into_inner()).retain(|e| e.ids != ids);
    }

    /// The served family's tokenizer from `dir`: another model's is refused.
    pub fn for_served(dir: &Path) -> io::Result<Self> {
        let t = Self::load(dir)?;
        if t.nemo != crate::nemo::served() {
            let is = if t.nemo { "NemoChonk's (config \"arch\": \"nemochonk\", or STRATA_API_DIALECT=mistral)" } else { "Qwen4's" };
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("this tokenizer is {is}, the server is set to the family {}", crate::dialect::current().name)));
        }
        Ok(t)
    }

    fn encode_plain(&self, mut text: &str, ids: &mut Vec<u32>) {
        while !text.is_empty() {
            let piece = self
                .split
                .captures(text)
                .expect("the pattern covers all text");
            let mut end = piece.get(0).unwrap().end();
            // Implement \s+(?!\S) before the final \s+ alternative.
            if piece.get(if self.nemo { 2 } else { 1 }).is_some() && end < text.len() {
                let last = text[..end].char_indices().next_back().unwrap().0;
                if last != 0 {
                    end = last;
                }
            }
            // a run of digits is cut into threes from its right end
            if let Some(digits) = piece.get(1).filter(|_| self.nemo) {
                let n = digits.as_str().chars().count();
                end = digits.as_str().char_indices().nth((n - 1) % 3 + 1).map_or(end, |c| c.0);
            }
            let word = &text[..end];
            let mapped: String = word
                .bytes()
                .map(|byte| self.byte_chars[byte as usize])
                .collect();
            if let Some(id) = self.vocab.get(&mapped).filter(|id| !self.nemo || **id >= 1000) {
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

    /// Whether this token ends a reply.
    pub fn ends(&self, id: u32) -> bool {
        if self.nemo { id == crate::nemo::END } else { matches!(id, 248044 | 248046) }
    }

    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.decoded.get(id as usize)?.as_deref()
    }

    /// How many tokens the model's vocabulary has (the Python server's `len(tok.tokens)`)
    pub fn len(&self) -> usize {
        self.decoded.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-written literal scanner finds what the regex alternation finds, over texts full of special-token fragments and non-ASCII
    /// (needs the pack's tokenizer; skipped when it is not there).
    #[test]
    fn literal_scanner_equals_the_regex() {
        let dir = std::env::var("STRATA_API_TOKENIZER").unwrap_or_else(|_| "/nvme/stratarustus-prod/pack/tokenizer".into());
        let Ok(tok) = Tokenizer::load(Path::new(&dir)) else { return };
        let mut specials: Vec<&str> = tok.vocab.keys().filter(|t| t.starts_with('<') && t.ends_with('>')).map(|t| t.as_str()).collect();
        specials.extend(["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]);
        specials.sort_unstable();
        specials.dedup();
        assert!(specials.len() > 10, "{}", specials.len());
        let regex = literals(specials.clone());
        let scanner = Literals::new(specials.clone());
        let mut seed = 99u64;
        let mut next = move |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % n.max(1)
        };
        let pieces = ["a", "bc", " ", "\n", "<", ">", "|", "/", "<|", "|>", "</", "<think", "think>", "é", "你", "🧪", "x<y", "<<think>>", "<|im_start|", "<|im_end|><|im_start|>"];
        for round in 0..400 {
            let mut text = String::new();
            for _ in 0..next(60) + 1 {
                if next(4) == 0 {
                    text.push_str(specials[next(specials.len())]);
                } else {
                    text.push_str(pieces[next(pieces.len())]);
                }
            }
            let want: Vec<_> = regex.find_iter(&text).map(|m| m.range()).collect();
            let got: Vec<_> = scanner.find_iter(&text).collect();
            assert_eq!(got, want, "round {round}: {text:?}");
        }
    }

    /// The incremental encoder gives exactly the ids of a full encode, over growing, edited and unrelated prompts with plain spans
    /// (needs the pack's tokenizer; skipped when STRATA_API_TOKENIZER or the production pack is not there).
    #[test]
    fn prompt_encoder_equals_full_encode() {
        let dir = std::env::var("STRATA_API_TOKENIZER").unwrap_or_else(|_| "/nvme/stratarustus-prod/pack/tokenizer".into());
        let Ok(tok) = Tokenizer::load(Path::new(&dir)) else { return };
        let mut seed = 12345u64;
        let mut next = move |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % n.max(1)
        };
        let words = ["alpha", "Beta", "gamma_delta", "42", " 7.5", "naïve", "你好", "🧪", "x=1;", "\n\n", "    ", "</think>", "<think>", "<|im_end|>", "<|im_start|>", "<tool_call>", "é", "\t"];
        let make = |next: &mut dyn FnMut(usize) -> usize, parts: usize| -> (String, Vec<Range<usize>>) {
            let mut text = String::from("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n");
            let mut plain = Vec::new();
            for _ in 0..parts {
                text.push_str(["<|im_start|>user\n", "<|im_start|>assistant\n<think>", "<|im_start|>tool\n"][next(3)]);
                for _ in 0..next(12) + 1 {
                    let w = words[next(words.len())];
                    if w.starts_with('<') && next(2) == 0 {
                        // a quoted special token: plain text
                        plain.push(text.len()..text.len() + w.len());
                    }
                    text.push_str(w);
                    text.push(' ');
                }
                text.push_str("<|im_end|>\n");
            }
            (text, plain)
        };
        let mut conversation = make(&mut next, 3);
        for round in 0..60 {
            let (more_text, more_plain) = make(&mut next, 2);
            let base = conversation.0.len();
            // a follow-up turn: the old text plus new parts; every 7th round an edit inside the old text; every 11th an unrelated prompt
            let (text, plain) = if round % 11 == 10 {
                make(&mut next, 4)
            } else if round % 7 == 6 {
                let cut = conversation.0.char_indices().map(|c| c.0).nth(next(conversation.0.chars().count())).unwrap_or(0);
                let mut t = conversation.0[..cut].to_string();
                t.push_str(&more_text);
                let p: Vec<_> = conversation.1.iter().filter(|r| r.end <= cut).cloned().chain(more_plain.iter().map(|r| r.start + cut..r.end + cut)).collect();
                (t, p)
            } else {
                let mut t = conversation.0.clone();
                t.push_str(&more_text);
                let p: Vec<_> = conversation.1.iter().cloned().chain(more_plain.iter().map(|r| r.start + base..r.end + base)).collect();
                (t, p)
            };
            assert_eq!(tok.encode_prompt(&text, &plain, true), tok.encode(&text, &plain), "round {round}");
            conversation = (text, plain);
        }
    }
}
