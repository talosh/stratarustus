// A small backtracking regular-expression engine with Python `re` semantics, for the patterns of the output parser
// (ported from the Python server's serve/frontend.py, which is the oracle: bench/serve/parser_oracle.py).
//
// Why not the `regex` crate: its fast paths pull in `memchr`, which carries AVX2 code (AGENTS.md rule 9: no instruction above SSE4.2
// anywhere in the runtime or its dependencies, audited with objdump). The parser's patterns are short and run on short windows, so
// a plain backtracking matcher is enough.
//
// Supported: literals and escapes (\s \S \d \w \. \- \" ...), classes [...] with ranges / negation / \s, `.`, groups (capturing,
// `(?:`, lookahead `(?=` and `(?!`), alternation, quantifiers * + ? {n} {n,m} (greedy and lazy `?`), `^`, `$` (Python's: the end,
// or before a final newline), flags S (dotall) and I (ignore case). Offsets are byte offsets into the haystack.

#[derive(Debug, Clone)]
enum Item {
    Range(char, char),
    Space(bool),
    Digit(bool),
    Word(bool),
}

#[derive(Debug, Clone)]
enum Node {
    Char(char),
    Any,
    Class(Vec<Item>, bool),
    Space(bool),
    Digit(bool),
    Word(bool),
    Start,
    End,
    /// `\b`: between a word character and a non-word one (or the edge of the text)
    WordEdge,
    Group(Box<Node>, Option<usize>),
    Look(Box<Node>, bool),
    Alt(Vec<Node>),
    Seq(Vec<Node>),
    Rep(Box<Node>, usize, usize, bool),
}

pub type Caps = Vec<Option<(usize, usize)>>;

pub struct Re {
    node: Node,
    groups: usize,
    dotall: bool,
    icase: bool,
}

/// Python's `str.isspace` (what `\s` and `str.strip()` use): Unicode white space and the four information separators.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    groups: usize,
    _p: std::marker::PhantomData<&'a ()>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn alt(&mut self) -> Node {
        let mut branches = vec![self.seq()];
        while self.eat('|') {
            branches.push(self.seq());
        }
        if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::Alt(branches)
        }
    }

    fn seq(&mut self) -> Node {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom();
            items.push(self.quantified(atom));
        }
        Node::Seq(items)
    }

    fn quantified(&mut self, atom: Node) -> Node {
        let (min, max) = match self.peek() {
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('?') => (0, 1),
            Some('{') => {
                let save = self.pos;
                self.pos += 1;
                let mut a = String::new();
                while let Some(c) = self.peek().filter(|c| c.is_ascii_digit()) {
                    a.push(c);
                    self.pos += 1;
                }
                let mut b = None;
                if self.eat(',') {
                    let mut t = String::new();
                    while let Some(c) = self.peek().filter(|c| c.is_ascii_digit()) {
                        t.push(c);
                        self.pos += 1;
                    }
                    b = Some(t);
                }
                if !self.eat('}') || a.is_empty() {
                    self.pos = save;
                    return atom;
                }
                let lo: usize = a.parse().unwrap();
                let hi = match b {
                    None => lo,
                    Some(t) if t.is_empty() => usize::MAX,
                    Some(t) => t.parse().unwrap(),
                };
                self.pos -= 1; // so the common `self.pos += 1` below lands after `}`
                (lo, hi)
            }
            _ => return atom,
        };
        self.pos += 1;
        let greedy = !self.eat('?');
        Node::Rep(Box::new(atom), min, max, greedy)
    }

    fn escape(&mut self) -> Node {
        let c = self.peek().expect("a pattern does not end in a backslash");
        self.pos += 1;
        match c {
            's' => Node::Space(true),
            'S' => Node::Space(false),
            'd' => Node::Digit(true),
            'D' => Node::Digit(false),
            'w' => Node::Word(true),
            'W' => Node::Word(false),
            'n' => Node::Char('\n'),
            't' => Node::Char('\t'),
            'r' => Node::Char('\r'),
            'b' => Node::WordEdge,
            other => Node::Char(other),
        }
    }

    fn atom(&mut self) -> Node {
        let c = self.peek().unwrap();
        self.pos += 1;
        match c {
            '(' => {
                let mut capture = true;
                let mut look = None;
                if self.eat('?') {
                    capture = false;
                    if self.eat(':') {
                    } else if self.eat('=') {
                        look = Some(false);
                    } else if self.eat('!') {
                        look = Some(true);
                    } else {
                        panic!("unsupported group syntax");
                    }
                }
                let index = if capture {
                    self.groups += 1;
                    Some(self.groups)
                } else {
                    None
                };
                let inner = self.alt();
                assert!(self.eat(')'), "unclosed group");
                match look {
                    Some(neg) => Node::Look(Box::new(inner), neg),
                    None => Node::Group(Box::new(inner), index),
                }
            }
            '[' => {
                let neg = self.eat('^');
                let mut items = Vec::new();
                let mut first = true;
                loop {
                    let c = self.peek().expect("unclosed class");
                    self.pos += 1;
                    if c == ']' && !first {
                        break;
                    }
                    first = false;
                    let lo = if c == '\\' {
                        match self.escape() {
                            Node::Space(p) => {
                                items.push(Item::Space(p));
                                continue;
                            }
                            Node::Digit(p) => {
                                items.push(Item::Digit(p));
                                continue;
                            }
                            Node::Word(p) => {
                                items.push(Item::Word(p));
                                continue;
                            }
                            Node::Char(ch) => ch,
                            _ => unreachable!(),
                        }
                    } else {
                        c
                    };
                    if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|n| *n != ']') {
                        self.pos += 1;
                        let mut hi = self.peek().unwrap();
                        self.pos += 1;
                        if hi == '\\' {
                            if let Node::Char(ch) = self.escape() {
                                hi = ch;
                            }
                        }
                        items.push(Item::Range(lo, hi));
                    } else {
                        items.push(Item::Range(lo, lo));
                    }
                }
                Node::Class(items, neg)
            }
            '.' => Node::Any,
            '^' => Node::Start,
            '$' => Node::End,
            '\\' => self.escape(),
            other => Node::Char(other),
        }
    }
}

impl Re {
    /// `flags`: any of 'S' (dotall), 'I' (ignore case).
    pub fn new(pattern: &str, flags: &str) -> Re {
        let mut p = Parser { chars: pattern.chars().collect(), pos: 0, groups: 0, _p: std::marker::PhantomData };
        let node = p.alt();
        assert!(p.pos == p.chars.len(), "unbalanced pattern {pattern}");
        Re { node, groups: p.groups, dotall: flags.contains('S'), icase: flags.contains('I') }
    }

    fn eq(&self, a: char, b: char) -> bool {
        a == b || (self.icase && a.to_lowercase().eq(b.to_lowercase()))
    }

    fn class_has(&self, items: &[Item], neg: bool, c: char) -> bool {
        let hit = items.iter().any(|it| match it {
            Item::Range(lo, hi) => (*lo..=*hi).contains(&c) || (self.icase && {
                let l = c.to_lowercase().next().unwrap_or(c);
                let u = c.to_uppercase().next().unwrap_or(c);
                (*lo..=*hi).contains(&l) || (*lo..=*hi).contains(&u)
            }),
            Item::Space(p) => py_space(c) == *p,
            Item::Digit(p) => c.is_ascii_digit() == *p,
            Item::Word(p) => is_word(c) == *p,
        });
        hit != neg
    }

    fn m(&self, n: &Node, s: &str, i: usize, caps: &mut Caps, k: &mut dyn FnMut(usize, &mut Caps) -> bool) -> bool {
        match n {
            Node::Char(c) => match s[i..].chars().next() {
                Some(x) if self.eq(x, *c) => k(i + x.len_utf8(), caps),
                _ => false,
            },
            Node::Any => match s[i..].chars().next() {
                Some(x) if self.dotall || x != '\n' => k(i + x.len_utf8(), caps),
                _ => false,
            },
            Node::Class(items, neg) => match s[i..].chars().next() {
                Some(x) if self.class_has(items, *neg, x) => k(i + x.len_utf8(), caps),
                _ => false,
            },
            Node::Space(p) => match s[i..].chars().next() {
                Some(x) if py_space(x) == *p => k(i + x.len_utf8(), caps),
                _ => false,
            },
            Node::Digit(p) => match s[i..].chars().next() {
                Some(x) if x.is_ascii_digit() == *p => k(i + x.len_utf8(), caps),
                _ => false,
            },
            Node::Word(p) => match s[i..].chars().next() {
                Some(x) if is_word(x) == *p => k(i + x.len_utf8(), caps),
                _ => false,
            },
            Node::Start => i == 0 && k(i, caps),
            Node::WordEdge => {
                let before = s[..i].chars().next_back().is_some_and(is_word);
                let after = s[i..].chars().next().is_some_and(is_word);
                before != after && k(i, caps)
            }
            Node::End => (i == s.len() || (i + 1 == s.len() && s.as_bytes()[i] == b'\n')) && k(i, caps),
            Node::Group(inner, index) => {
                let index = *index;
                let start = i;
                self.m(inner, s, i, caps, &mut |j, caps: &mut Caps| {
                    let old = index.and_then(|g| caps[g]);
                    if let Some(g) = index {
                        caps[g] = Some((start, j));
                    }
                    if k(j, caps) {
                        true
                    } else {
                        if let Some(g) = index {
                            caps[g] = old;
                        }
                        false
                    }
                })
            }
            Node::Look(inner, neg) => {
                let mut scratch = caps.clone();
                let found = self.m(inner, s, i, &mut scratch, &mut |_, _| true);
                if found != *neg {
                    k(i, caps)
                } else {
                    false
                }
            }
            Node::Alt(branches) => branches.iter().any(|b| self.m(b, s, i, caps, k)),
            Node::Seq(items) => self.seq(items, s, i, caps, k),
            Node::Rep(inner, min, max, greedy) => self.rep(inner, *min, *max, *greedy, 0, s, i, caps, k),
        }
    }

    fn seq(&self, items: &[Node], s: &str, i: usize, caps: &mut Caps, k: &mut dyn FnMut(usize, &mut Caps) -> bool) -> bool {
        match items.split_first() {
            None => k(i, caps),
            Some((first, rest)) => self.m(first, s, i, caps, &mut |j, caps: &mut Caps| self.seq(rest, s, j, caps, k)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rep(
        &self, inner: &Node, min: usize, max: usize, greedy: bool, count: usize, s: &str, i: usize, caps: &mut Caps,
        k: &mut dyn FnMut(usize, &mut Caps) -> bool,
    ) -> bool {
        let mut more = |caps: &mut Caps, k: &mut dyn FnMut(usize, &mut Caps) -> bool| -> bool {
            count < max
                && self.m(inner, s, i, caps, &mut |j, caps: &mut Caps| {
                    if j == i && count >= min {
                        return false; // an empty iteration makes no progress
                    }
                    self.rep(inner, min, max, greedy, count + 1, s, j, caps, k)
                })
        };
        if count < min {
            return more(caps, k);
        }
        if greedy {
            more(caps, k) || k(i, caps)
        } else {
            k(i, caps) || more(caps, k)
        }
    }

    fn run(&self, s: &str, at: usize, full: bool) -> Option<Caps> {
        let mut caps: Caps = vec![None; self.groups + 1];
        let mut end = None;
        let ok = self.m(&self.node, s, at, &mut caps, &mut |j, _| {
            if full && j != s.len() {
                return false;
            }
            end = Some(j);
            true
        });
        if ok {
            caps[0] = Some((at, end.unwrap()));
            Some(caps)
        } else {
            None
        }
    }

    /// `re.match(s[at:])`: anchored at `at`.
    pub fn match_at(&self, s: &str, at: usize) -> Option<Caps> {
        self.run(s, at, false)
    }

    pub fn is_match(&self, s: &str) -> bool {
        self.run(s, 0, false).is_some()
    }

    pub fn fullmatch(&self, s: &str) -> Option<Caps> {
        self.run(s, 0, true)
    }

    /// `re.search(s, at)`: the leftmost match at or after `at`.
    pub fn search(&self, s: &str, at: usize) -> Option<Caps> {
        let mut i = at;
        loop {
            if let Some(c) = self.run(s, i, false) {
                return Some(c);
            }
            match s[i..].chars().next() {
                Some(c) => i += c.len_utf8(),
                None => return None,
            }
        }
    }

    /// `re.finditer(s, at)`: non-overlapping matches.
    pub fn find_all(&self, s: &str, at: usize) -> Vec<Caps> {
        let mut out = Vec::new();
        let mut i = at;
        while i <= s.len() {
            match self.search(s, i) {
                Some(c) => {
                    let (a, b) = c[0].unwrap();
                    i = if b == a { b + s[b..].chars().next().map_or(1, |c| c.len_utf8()) } else { b };
                    out.push(c);
                }
                None => break,
            }
        }
        out
    }
}

pub fn group<'a>(s: &'a str, caps: &Caps, n: usize) -> &'a str {
    caps[n].map_or("", |(a, b)| &s[a..b])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(p: &str, f: &str, s: &str) -> Option<String> {
        Re::new(p, f).match_at(s, 0).map(|c| group(s, &c, 0).to_string())
    }

    #[test]
    fn python_semantics() {
        assert_eq!(m(r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>", "", "< function = foo >x").as_deref(), Some("< function = foo >"));
        assert_eq!(m(r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>", "", "<toolcall>\n<function=a>").as_deref(), Some("<toolcall>\n<function=a>"));
        assert!(Re::new(r"[^<>]{0,80}$", "").fullmatch("abc").is_some());
        assert!(Re::new(r"<function=\s*[^<>\s]*\s*", "").fullmatch("<function=ab ").is_some());
        // lookahead with dotall, lazy body
        let re = Re::new(r"<tool_call>\s*<function=\s*(tools)\s*>(?!.*</function>)", "S");
        assert!(re.search("x<tool_call><function=tools>a", 0).is_some());
        assert!(re.search("x<tool_call><function=tools>a</function>", 0).is_none());
        let re = Re::new(r"(<tool_call>\s*)<function=\s*(tools)\s*>(.*?)</function>", "S");
        let c = re.search("zz<tool_call> <function=tools>a\nb</function>c</function>", 0).unwrap();
        assert_eq!(group("zz<tool_call> <function=tools>a\nb</function>c</function>", &c, 3), "a\nb");
        // `$` also matches before a final newline; classes with \s; case folding
        assert!(Re::new(r"abc$", "").search("abc\n", 0).is_some());
        assert_eq!(m(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", "I", "```JSON \n  {").as_deref(), Some("```JSON \n  "));
        // the nested optional chain of _INVOKE_PART
        let part = Re::new(r#"<(?:i(?:n(?:v(?:o(?:k(?:e(?:\s+(?:n(?:a(?:m(?:e(?:=(?:"[^"<>\n]*"?)?)?)?)?)?)?)?)?)?)?)?)?)?\s*$"#, "");
        assert!(part.match_at("<invoke na", 0).is_some());
        assert!(part.match_at("<invoke name=\"x", 0).is_some());
        assert!(part.match_at("<invoke name=\"x\">", 0).is_none());
        assert_eq!(Re::new(r"a{2,3}", "").find_all("aaaaaaa", 0).len(), 2);
    }
}
