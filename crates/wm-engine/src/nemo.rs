//! NemoChonk on two cards (docs/NEMOCHONK.md): windows of up to `WIN` tokens, the last of them drafted. The mathematics is `wm_ref::nemo`'s, the kernels are `wm_cuda::nemo`.
//!
//! Every matrix in front of heads or inner rows is split by rows, the matrix after them by columns: each card then holds one addend of the block's 3072 output
//! values, and the two are exchanged and summed (a + b is the same number on both cards, so their streams stay bitwise equal). An expert is split along its 4096
//! inner rows the same way. What has no useful split (router, latent projections, attention's one key / value head) runs on both cards.
//!
//! A window, with the drafter in front of it, is one captured graph per card, launched together: the cards wait for each other's addends inside kernels, and the host only follows the routings through
//! flags in its memory. Router and experts read the streams before the block's mixer, and their sum is needed after the shared expert: an expert that is not in
//! VRAM has that long to come from the CPU (`pool.rs`, `tier.rs`).
//!
//! A window's rows are all computed; `State::keep` says how many count. The recurrences have a bank of states per row and go on from the last kept row's, cache entries
//! behind the kept rows are written over: nothing is copied back. The drafter (the model's extra block) reads pairs (hidden state of token i, token i + 1).
pub mod bulk;
mod chunk;
mod names;
pub mod pool;
pub mod ram;
mod talk;
mod tier;
mod vocab;
pub use talk::{Want, Told, Wish};
pub use chunk::Read;
use super::{e, R};
use vocab::{Vocab, COMMON};
use std::sync::Mutex;
use std::time::Instant;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, Ordering::*};
use wm_core::gguf::{GgufFile, TensorInfo};
use wm_cuda::{self as cu, nemo::{self as k, Mat}, DeviceBuffer, Graph, PinnedHost};
use wm_ref::nemo::{self as rf, AD, AHEADS, DIM, DK, DSA_TOPK, DV, EXPERTS, HEADS, HH, ID, IHEADS, INTER, LATENT, STREAMS, TOP, VOCAB};

pub(crate) const BLOCKS: usize = 40;
/// Rows of a window at most, drafts among them; the kernels take up to 16.
pub const WIN: usize = 16;
/// For windows with drafts copied from the text (`copy::Copier`): how many rows, and what they cost in ms (2x 16 GB without NVLink, `nemo_run --after .. --rows 0,4,8,16`).
pub const COPY_ROWS: [usize; 3] = [4, 8, WIN];
pub const COST: crate::copy::Cost = crate::copy::Cost { drafted: 13.6, base: 7.6, row: 1.86 };
/// Drafts of the drafter's own in a window at most.
pub const DRAFTS: usize = 5;
/// How many of them a window gets (NM60): a draft joins while the drafter gives it and all before it together at least the first, and another one is drafted while that is at
/// least the second. Fitted to 6,457 places of 14 texts, flat around these values; more than four drafts bring nothing (`bench/nemochonk/cutfit.py`).
const CUTS: [f32; 2] = [0.4, 0.9];
/// The drafter's block, and the ints a graph starts from: (position, window number, bank to start from) of the window and of each drafter pass; the drafter's
/// catch-up tokens; the window's tokens; `PICK`.
const DRAFTER: usize = 40;
const INTS: usize = 3 * (1 + DRAFTS) + 2 * WIN + 5;
const PAIRS: usize = 3 * (1 + DRAFTS);
const TOKENS: usize = PAIRS + WIN;
/// Exchanges between the cards go through places in the receiver's memory (`kernels/xpack.cuh`), in words: `XSUMS` for sums, two for latents, one for the best tokens; the model's, then
/// the drafter's. The model takes its two places for sums, and those for latents, in turn, each with the marks 0 and 1 in turn. A pass of the drafter uses each place once: its rows'
/// marks change from pass to pass (`State::marks`).
const XSUMS: usize = 3;
const XSUM: usize = WIN * DIM / k::PACKED;
const XLAT: usize = WIN * LATENT / k::PACKED;
const XBEST: usize = 4 * WIN;
const XCHG: usize = XSUMS * XSUM + 2 * XLAT + XBEST;
/// Which of the drafter's catch-up rows is the last real one.
const PICK: usize = TOKENS + WIN;
/// rows of pictures the embedding table has room for behind the vocabulary (`set_images`): 16,384 are 98 MB of page-locked memory
const PICTURE_ROWS: usize = 16384;

/// what `embed` reads for the token of a cell: its picture's row, else the token's
fn vid(pics: &std::collections::HashMap<usize, u32>, cell: usize, tok: u32) -> i32 {
    if pics.is_empty() {
        return tok as i32;
    }
    pics.get(&cell).copied().unwrap_or(tok) as i32
}
/// `Ask::within`, an f32.
const WITHIN: usize = PICK + 1;
/// (position, 0, bank to start from) of the second conversation in a window.
const GUEST: usize = WITHIN + 1;
/// Rows of a window of two conversations at most: up to there `in8.cuh` keeps a row's place whatever the others are.
pub const JOINT: usize = 8;
/// Numbers of rows the drafter catches up on at once, with drafts to follow and without: what is missing is filled up with rows that mean nothing and are written over later, so that few
/// different graphs are needed.
const CATCH: [&[usize]; 2] = [&[1, 2, 3, 4, 8, WIN], &[4, WIN]];
const EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-6;
const BF16: u32 = 30;
/// A card's share of the heads, of an expert's inner rows and of the recurrence's channels.
const NH: usize = HEADS / 2;
const NA: usize = AHEADS / 2;
const FF: usize = INTER / 2;
const CH: usize = NH * (DK + HH * DK + HH * DV);
const PARTS: usize = 16;
/// MiB per card left free after loading, for what is made later: captured graphs, events (WM_NEMO_MARGIN_MIB). On two RTX 5000 186 were taken within half an hour, with
/// windows of up to 16 rows and a compaction beside (320 left 36 free, 2026-12-26). A conversation's memory is not part of it: its slots are counted by `state_slots`.
fn margin() -> usize {
    std::env::var("WM_NEMO_MARGIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(448) << 20
}
/// Tokens a conversation's memory grows by (`Nemo::grow`; WM_NEMO_GROW: others, 0: it takes the room of the longest one at once).
fn step_by() -> usize {
    std::env::var("WM_NEMO_GROW").ok().and_then(|v| v.parse().ok()).unwrap_or(16384)
}
fn coarse() -> bool {
    std::env::var("WM_NEMO_FINE").map_or(true, |v| v != "1")
}
/// The room to give a conversation that is to hold `tokens` and may come to hold `most`.
fn roomy(tokens: usize, most: usize) -> usize {
    match step_by() {
        0 => most,
        by => (tokens + by / 4).next_multiple_of(by).min(most),
    }
}

type Fb = DeviceBuffer<f32>;
type Cache = DeviceBuffer<u16>;
/// Tokens beyond the common ones (`vocab`) that a card keeps at hand for the drafter: those the conversations had lately (`names`).
const NAMES: usize = 8192;

// a row's attention weights leave room for the lists of its choice of keys, which comes before them
const _: () = assert!(k::list_words(1) <= NA * DSA_TOPK);
/// Scratch for `k::select_tc`'s lists, which lies where the attention's weights go later; WM_NEMO_LIST=0: none.
fn lists(aw: *mut f32) -> *mut u32 {
    if std::env::var("WM_NEMO_LIST").as_deref() == Ok("0") { null_mut() } else { aw.cast() }
}

struct Conn {
    read: Fb,
    write: Fb,
    keep: Fb,
}
enum Mix {
    /// `inp`: rows u (q, k, v), gate, alpha, beta of the card's heads, one matrix; `out` [3072][768]
    Gdp { inp: Mat, out: Mat, conv: Fb, a: Fb, dt: Fb, norm: Fb },
    /// `kv`: key rows, value rows, indexer key rows; `iq`: indexer query rows; `iw`: head weights for prompt chunks, `iwx`: the same as [3072][4] for windows (NM110)
    Dsa { q: Mat, kv: Mat, out: Mat, iq: Mat, iw: Mat, iwx: DeviceBuffer<u16>, kn: [Fb; 2], qn: [Fb; 2], tc: bool, fit: Option<(i32, i32)> },
}
struct Moe {
    read: Fb,
    pre: Fb,
    gate: Mat,
    bias: Fb,
    down: Mat,
    norm: Fb,
    up: Mat,
}
struct Ffn {
    conn: Conn,
    norm: Fb,
    inter: usize,
    up: Mat,
    down: Mat,
    moe: Option<Moe>,
}
struct Block {
    conn: Conn,
    norm: Fb,
    mix: Mix,
    ffn: Option<Ffn>,
}
/// The drafter on one card: `eh` is the embedding's half of its input projection on card 0, the hidden state's on card 1.
struct Draft {
    enorm: Fb,
    hnorm: Fb,
    eh: Mat,
    norm: Fb,
    mix: Mix,
    ffn_norm: Fb,
    up: Mat,
    down: Mat,
    moe: Moe,
    out: Fb,
}
struct Card {
    /// see `eight`
    eight: bool,
    draft: Option<Draft>,
    blocks: Vec<Block>,
    head_read: Fb,
    head_norm: Fb,
    head: k::Head,
    /// the token of each of its rows
    tokens: DeviceBuffer<i32>,
}
pub struct Nemo<'a> {
    ferry: talk::Ferry,
    /// what reading prompts keeps; the first field, since its threads use the tier's memory
    kit: Mutex<Vec<chunk::Kit>>,
    _files: &'a [GgufFile],
    /// the next free slot behind the vocabulary of `emb` (a ring)
    picture_next: Mutex<usize>,
    /// the token embeddings, read by the cards
    emb: PinnedHost<u16>,
    devs: [i32; 2],
    cap: usize,
    peer: bool,
    cards: [Card; 2],
    /// block of each MoE layer
    moe: Vec<usize>,
    tier: Mutex<tier::Tier>,
    /// the tier's table on each card
    tables: [DeviceBuffer<i32>; 2],
    names: Mutex<names::Names>,
    second: Launcher,
    /// the slot pools on the cards
    pool: [usize; 2],
    quiet: pool::Quiet,
    pub slots: usize,
    /// a window's experts are a branch of its graph
    fork: bool,
    /// tests: see `k::Ballast`
    ballast: [Option<k::Ballast>; 2],
}

/// Launches the second card's graphs from a thread of its own; when that has lost its core, whoever waits for it launches them (NM112).
struct Launcher {
    dev: i32,
    /// the graph to launch / `LAUNCHED`, `FAILED`, `BEGUN`, or `END` for the thread
    job: std::sync::Arc<std::sync::atomic::AtomicIsize>,
    thread: Option<std::thread::JoinHandle<()>>,
}
const LAUNCHED: isize = 0;
const FAILED: isize = -1;
const BEGUN: isize = 1;
const END: isize = 2;
impl Launcher {
    fn new(dev: i32) -> Self {
        let job = std::sync::Arc::new(std::sync::atomic::AtomicIsize::new(LAUNCHED));
        let j = job.clone();
        let thread = std::thread::spawn(move || {
            let ok = cu::set_device(dev).is_ok();
            loop {
                match j.load(Acquire) {
                    LAUNCHED | FAILED => std::thread::park(),
                    END => return,
                    g => {
                        if j.compare_exchange(g, BEGUN, AcqRel, Acquire).is_ok() {
                            // SAFETY: `go` was given a graph that lives until `done` has seen the end of this
                            j.store(if ok && unsafe { &*(g as *const Graph) }.launch().is_ok() { LAUNCHED } else { FAILED }, Release);
                        }
                    }
                }
            }
        });
        Launcher { dev, job, thread: Some(thread) }
    }
    fn go(&self, g: &Graph) {
        self.job.store(g as *const Graph as isize, Release);
        self.thread.as_ref().unwrap().thread().unpark();
    }
    /// Until `g`, which `go` was given, is launched. True: by this thread, whose current card is now the second one.
    fn done(&self, g: &Graph) -> R<bool> {
        if self.job.compare_exchange(g as *const Graph as isize, LAUNCHED, AcqRel, Acquire).is_ok() {
            // not begun yet
            return cu::set_device(self.dev).and_then(|_| g.launch()).map(|_| true).map_err(e);
        }
        loop {
            match self.job.load(Acquire) {
                LAUNCHED => return Ok(false),
                FAILED => return Err("launching the second card's graph failed".into()),
                _ => std::hint::spin_loop(),
            }
        }
    }
}
impl Drop for Launcher {
    fn drop(&mut self) {
        self.job.store(END, Release);
        let t = self.thread.take().unwrap();
        t.thread().unpark();
        drop(t.join());
    }
}
struct Src<'a>(&'a [GgufFile]);
impl<'a> Src<'a> {
    fn find(&self, n: &str) -> Option<(&'a GgufFile, &'a TensorInfo)> {
        self.0.iter().find_map(|f| f.tensor(n).map(|t| (f, t)))
    }
    fn raw(&self, n: &str) -> R<(&'a [u8], u32, usize)> {
        let (f, t) = self.find(n).ok_or(format!("no tensor {n}"))?;
        Ok((f.tensor_data(t), t.type_id, t.n_elements() as usize))
    }
    fn forget(&self, part: &[u8]) {
        self.0.iter().any(|f| f.forget(part));
    }
    fn vec(&self, n: &str, len: usize) -> R<Vec<f32>> {
        let (b, ty, m) = self.raw(n)?;
        if m != len || ty != 0 {
            return Err(format!("{n}: {m} values of type {ty}, expected {len} f32"));
        }
        Ok(b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
    /// Part of the matrix [rows][k] as BF16 bits: the row ranges `rs` one after the other, of each the columns `c0 .. c1`. An f32 tensor must hold BF16 values; the
    /// drafter's matrices (Q8_0 or f32) are rounded.
    fn mat(&self, n: &str, k: usize, rows: usize, rs: &[(usize, usize)], c0: usize, c1: usize) -> R<Vec<u16>> {
        let (b, ty, m) = self.raw(n)?;
        let round = n.starts_with("blk.40.");
        if m != k * rows || !matches!(ty, 0 | BF16) && !(ty == 8 && round) {
            return Err(format!("{n}: {m} values of type {ty}, expected {rows} x {k} BF16"));
        }
        let mut v = Vec::with_capacity(rs.iter().map(|r| r.1 - r.0).sum::<usize>() * (c1 - c0));
        for r in rs.iter().flat_map(|r| r.0..r.1) {
            if ty == 8 {
                for g in c0 / 32..c1 / 32 {
                    let b = &b[(r * k / 32 + g) * 34..][..34];
                    let d = f16(u16::from_le_bytes([b[0], b[1]]));
                    v.extend(b[2..].iter().map(|&q| (rf::bf(d * q as i8 as f32).to_bits() >> 16) as u16));
                }
            } else if ty == BF16 {
                v.extend(b[(r * k + c0) * 2..(r * k + c1) * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
            } else {
                for b in b[(r * k + c0) * 4..(r * k + c1) * 4].chunks_exact(4) {
                    if round {
                        v.push((rf::bf(f32::from_le_bytes(b.try_into().unwrap())).to_bits() >> 16) as u16);
                        continue;
                    }
                    if b[0] | b[1] != 0 {
                        return Err(format!("{n}: f32 values that BF16 does not hold"));
                    }
                    v.push(u16::from_le_bytes([b[2], b[3]]));
                }
            }
        }
        Ok(v)
    }
}
fn f16(h: u16) -> f32 {
    let (sign, exp, man) = (((h >> 15) as u32) << 31, (h >> 10) as i32 & 31, (h & 1023) as f32);
    let v = if exp == 0 { man * 2f32.powi(-24) } else { (1.0 + man / 1024.0) * 2f32.powi(exp - 15) };
    f32::from_bits(v.to_bits() | sign)
}
fn dev<T: Copy>(v: &[T]) -> R<DeviceBuffer<T>> {
    DeviceBuffer::from_slice(v).map_err(e)
}
/// A main matrix on the current card: 8 bits a weight on cards with tensor cores (the owner's default of 2026-12-25; lossy, NM29: KL 2e-3 with a noise of 1.1e-3), or as the
/// files have it in 12 bits: `WM_NEMO_BITS=12`, and always without tensor cores and for matrices of a few rows.
/// The output matrix: in two planes (NM36), unless `WM_NEMO_HEAD=1` asks for one pass or the format or the card has none.
fn head(w: &[u16]) -> R<k::Head> {
    let one = std::env::var("WM_NEMO_HEAD").is_ok_and(|v| v == "1") || std::env::var("WM_NEMO_BITS").is_ok_and(|b| b == "12");
    let names = std::env::var("WM_NEMO_NAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(NAMES).next_multiple_of(64);
    if one || !k::has_tc() { mat(w, DIM).map(k::Head::Plain) } else { k::Head::planes(w, names).map_err(e) }
}
/// Whether the main matrices have 8 bits a weight (`WM_NEMO_BITS=12` or no tensor cores: 12).
fn eight() -> bool {
    k::has_tc() && !std::env::var("WM_NEMO_BITS").is_ok_and(|b| b == "12")
}
fn mat(w: &[u16], k: usize) -> R<Mat> {
    if !eight() || k % 256 != 0 || w.len() / k < 64 { Mat::new(w, k) } else { Mat::new8(w, k) }.map_err(e)
}
fn zeros(n: usize) -> R<Fb> {
    dev(&vec![0f32; n])
}
fn bfs(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(rf::bf).collect()
}

/// The vocabulary's rows on card `c`, in the order of its share of the head.
fn head_rows(c: usize) -> Vec<(usize, usize)> {
    Vocab::get().token[c].iter().map(|&t| (t as usize, t as usize + 1)).collect()
}
impl Card {
    /// Card `c`'s share of block `b`'s attention.
    fn attention(s: &Src, c: usize, b: usize) -> R<Mix> {
        let half = |n: usize| (c * n / 2, (c + 1) * n / 2);
        let n = |t: &str| format!("blk.{b}.{t}");
        let w = |t: &str| format!("blk.{b}.{t}.weight");
        let rows = |t: &str, k: usize, rows: usize, rs: &[(usize, usize)]| s.mat(&w(t), k, rows, rs, 0, k);
        let cols = |t: &str, k: usize| s.mat(&w(t), k, DIM, &[(0, DIM)], half(k).0, half(k).1);
        let mut kv = rows("attn_k", DIM, AD, &[(0, AD)])?;
        kv.extend(rows("attn_v", DIM, AD, &[(0, AD)])?);
        kv.extend(rows("indexer.attn_k", DIM, ID, &[(0, ID)])?);
        let pair = |t: &str, len| -> R<[Fb; 2]> { Ok([dev(&bfs(s.vec(&w(t), len)?))?, dev(&bfs(s.vec(&n(&format!("{t}.bias")), len)?))?]) };
        // a normalised row has no value beyond sqrt(ID): what its weights can make of that bounds the keys
        let (kw, kb) = (s.vec(&w("indexer.k_norm"), ID)?, s.vec(&n("indexer.k_norm.bias"), ID)?);
        let most = kw.iter().zip(&kb).map(|(w, b)| w.abs() * (ID as f32).sqrt() + b.abs()).fold(0.0, f32::max) * 1.01;
        let tc = k::has_tc() && most < k::SELECT_KEYS && std::env::var("WM_NEMO_SELECT").as_deref() != Ok("0");
        // the input is a normalised row (of length sqrt(DIM)) times the norm's weights: no key or value is larger than a row of its matrix makes of that. The powers of two that fit
        // them into f16 (`k::attn_tc`); 5 % for rounding.
        let nw = s.vec(&w("attn_norm"), DIM)?;
        let fit = |rows: &[u16]| -> i32 {
            let most = rows.chunks(DIM).map(|r| r.iter().zip(&nw).map(|(&v, n)| (f32::from_bits((v as u32) << 16) * n).powi(2)).sum::<f32>()).fold(0f32, f32::max).sqrt() * (DIM as f32).sqrt() * 1.05;
            (65504.0 / most.max(1e-9)).log2().floor() as i32
        };
        let (ke, ve) = (fit(&kv[..AD * DIM]), fit(&kv[AD * DIM..2 * AD * DIM]));
        if std::env::var("WM_NEMO_FITS").is_ok() {
            eprintln!("[nemo] block {b}: keys fit f16 times 2^{ke}, values 2^{ve}");
        }
        let iw = rows("indexer.proj", DIM, IHEADS, &[(0, IHEADS)])?;
        let fit = (k::has_tc() && (0..=20).contains(&ke) && (0..=20).contains(&ve) && std::env::var("WM_NEMO_ATTN").as_deref() != Ok("0")).then_some((ke, ve));
        Ok(Mix::Dsa {
            q: mat(&rows("attn_q", DIM, AHEADS * AD, &[half(AHEADS * AD)])?, DIM)?,
            kv: mat(&kv, DIM)?,
            out: mat(&cols("attn_output", AHEADS * AD)?, NA * AD)?,
            iq: mat(&rows("indexer.attn_q_b", DIM, IHEADS * ID, &[(0, IHEADS * ID)])?, DIM)?,
            iwx: dev(&(0..DIM * IHEADS).map(|i| iw[i % IHEADS * DIM + i / IHEADS]).collect::<Vec<_>>())?,
            iw: mat(&iw, DIM)?,
            kn: pair("indexer.k_norm", ID)?,
            qn: pair("indexer.q_norm", DIM)?,
            tc,
            fit,
        })
    }
    /// Router and latent projections of block `b`; `read`: the streams' weights.
    fn router(s: &Src, b: usize, read: Fb) -> R<Moe> {
        let n = |t: &str| format!("blk.{b}.{t}");
        let w = |t: &str| format!("blk.{b}.{t}.weight");
        let rows = |t: &str, k: usize, rows: usize, rs: &[(usize, usize)]| s.mat(&w(t), k, rows, rs, 0, k);
        Ok(Moe {
            read,
            pre: dev(&bfs(s.vec(&w("ffn_pre_exp_norm"), DIM)?))?,
            gate: mat(&rows("ffn_gate_inp", DIM, EXPERTS, &[(0, EXPERTS)])?, DIM)?,
            bias: dev(&s.vec(&n("exp_probs_b.bias"), EXPERTS)?)?,
            down: mat(&rows("ffn_latent_down", DIM, LATENT, &[(0, LATENT)])?, DIM)?,
            norm: dev(&bfs(s.vec(&w("ffn_routed_norm"), LATENT)?))?,
            up: mat(&rows("ffn_latent_up", LATENT, DIM, &[(0, DIM)])?, LATENT)?,
        })
    }
    /// Card `c`'s share of the drafter, if the files have one.
    fn drafter(s: &Src, c: usize) -> R<Option<Draft>> {
        let w = |t: &str| format!("blk.{DRAFTER}.{t}.weight");
        if s.find(&w("nextn.eh_proj")).is_none() {
            return Ok(None);
        }
        let norm = |t: &str| -> R<Fb> { dev(&bfs(s.vec(&w(t), DIM)?)) };
        let half = (c * FF, (c + 1) * FF);
        Ok(Some(Draft {
            enorm: norm("nextn.enorm")?,
            hnorm: norm("nextn.hnorm")?,
            eh: mat(&s.mat(&w("nextn.eh_proj"), 2 * DIM, DIM, &[(0, DIM)], c * DIM, (c + 1) * DIM)?, DIM)?,
            norm: norm("attn_norm")?,
            mix: Card::attention(s, c, DRAFTER)?,
            ffn_norm: norm("ffn_norm")?,
            up: mat(&s.mat(&w("ffn_up_shexp"), DIM, INTER, &[half], 0, DIM)?, DIM)?,
            down: mat(&s.mat(&w("ffn_down_shexp"), INTER, DIM, &[(0, DIM)], half.0, half.1)?, FF)?,
            moe: Card::router(s, DRAFTER, zeros(STREAMS)?)?,
            out: norm("nextn.shared_head_norm")?,
        }))
    }
    /// Prompt chunks let each card multiply both halves of the drafter's first matrix (NM88) and, without a link, of what follows heads and inner rows (NM41): those matrices
    /// go to page-locked memory too, and with them the way up to those inner rows (NM91).
    fn share(cards: &[Card; 2], devs: [i32; 2], peer: bool) -> R<()> {
        if !k::has_tc() {
            return Ok(());
        }
        for (c, card) in cards.iter().enumerate() {
            cu::set_device(devs[c]).map_err(e)?;
            card.draft.as_ref().map_or(Ok(()), |d| d.eh.share()).map_err(e)?;
            for b in card.blocks.iter().filter(|_| !peer) {
                let (Mix::Gdp { out, .. } | Mix::Dsa { out, .. }) = &b.mix;
                out.share().map_err(e)?;
                if let Some(f) = b.ffn.as_ref().filter(|f| chunk::narrow(&f.down)) {
                    f.down.share().map_err(e)?;
                    if chunk::twice() {
                        f.up.share().map_err(e)?;
                    }
                }
            }
        }
        Ok(())
    }
    fn both(s: &Src, devs: [i32; 2]) -> R<[Card; 2]> {
        let load = |c: usize| -> R<Card> {
            cu::set_device(devs[c]).map_err(e)?;
            Card::load(s, c)
        };
        let (c0, c1) = std::thread::scope(|t| {
            let h = t.spawn(|| load(1));
            (load(0), h.join().unwrap())
        });
        Ok([c0?, c1?])
    }
    /// Card `c`'s share of everything but the experts (on the current device).
    fn load(s: &Src, c: usize) -> R<Card> {
        let half = |n: usize| (c * n / 2, (c + 1) * n / 2);
        // the card's heads out of `parts` runs of 24 x n rows
        let heads = |parts: usize, n: usize| -> Vec<(usize, usize)> { (0..parts).map(|p| ((p * HEADS + c * NH) * n, (p * HEADS + (c + 1) * NH) * n)).collect() };
        let mut blocks = vec![];
        for b in 0..BLOCKS {
            let n = |t: &str| format!("blk.{b}.{t}");
            let w = |t: &str| format!("blk.{b}.{t}.weight");
            let rows = |t: &str, k: usize, rows: usize, rs: &[(usize, usize)]| s.mat(&w(t), k, rows, rs, 0, k);
            let cols = |t: &str, k: usize| s.mat(&w(t), k, DIM, &[(0, DIM)], half(k).0, half(k).1);
            let conn = |kind: &str| -> R<Conn> {
                let m = s.vec(&w(&format!("hc_{kind}_mix")), STREAMS * STREAMS)?;
                if (0..9).any(|i| i % 4 != 0 && m[i] != 0.0) {
                    return Err(format!("blk.{b}.hc_{kind}_mix: not diagonal"));
                }
                Ok(Conn { read: dev(&s.vec(&w(&format!("hc_{kind}_read")), STREAMS)?)?, write: dev(&s.vec(&w(&format!("hc_{kind}_write")), STREAMS)?)?, keep: dev(&[m[0], m[4], m[8]])? })
            };
            let mix = if s.find(&n("ssm_a.weight")).is_some() {
                let mut inp = rows("attn_q", DIM, HEADS * DK, &heads(1, DK))?;
                inp.extend(rows("attn_k", DIM, HH * HEADS * DK, &heads(HH, DK))?);
                inp.extend(rows("attn_v", DIM, HH * HEADS * DV, &heads(HH, DV))?);
                inp.extend(rows("attn_gate", DIM, HEADS * DV, &heads(1, DV))?);
                inp.extend(rows("ssm_alpha", DIM, HEADS, &heads(1, 1))?);
                inp.extend(rows("ssm_beta", DIM, HH * HEADS, &heads(HH, 1))?);
                let conv = bfs(s.vec(&w("ssm_conv1d"), 4 * 2 * CH)?);
                let (kq, kk) = (HEADS * DK, HH * HEADS * DK);
                let cut: Vec<f32> = [(0, heads(1, DK)), (kq, heads(HH, DK)), (kq + kk, heads(HH, DV))].iter().flat_map(|(o, r)| r.iter().flat_map(|r| conv[4 * (o + r.0)..4 * (o + r.1)].to_vec()).collect::<Vec<_>>()).collect();
                let h = half(HEADS);
                Mix::Gdp {
                    inp: mat(&inp, DIM)?,
                    out: mat(&cols("attn_output", HEADS * DV)?, NH * DV)?,
                    conv: dev(&cut)?,
                    a: dev(&s.vec(&w("ssm_a"), HEADS)?[h.0..h.1])?,
                    dt: dev(&s.vec(&n("ssm_dt.bias"), HEADS)?[h.0..h.1])?,
                    norm: dev(&bfs(s.vec(&w("ssm_norm"), HEADS * DV)?)[h.0 * DV..h.1 * DV])?,
                }
            } else {
                Card::attention(s, c, b)?
            };
            let moe = s.find(&w("ffn_gate_inp")).is_some();
            let ffn = if moe || s.find(&w("ffn_up")).is_some() {
                let (up, down, inter) = if moe { ("ffn_up_shexp", "ffn_down_shexp", INTER) } else { ("ffn_up", "ffn_down", 12288) };
                Some(Ffn {
                    conn: conn("ffn")?,
                    norm: dev(&bfs(s.vec(&w("ffn_norm"), DIM)?))?,
                    inter: inter / 2,
                    up: mat(&rows(up, DIM, inter, &[half(inter)])?, DIM)?,
                    down: mat(&cols(down, inter)?, inter / 2)?,
                    moe: if moe {
                        Some(Card::router(s, b, dev(&s.vec(&w("hc_moe_read"), STREAMS)?)?)?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };
            blocks.push(Block { conn: conn("attn")?, norm: dev(&bfs(s.vec(&w("attn_norm"), DIM)?))?, mix, ffn });
        }
        Ok(Card {
            eight: eight(),
            draft: Card::drafter(s, c)?,
            blocks,
            head_read: dev(&s.vec("hc_head_read.weight", STREAMS)?)?,
            head_norm: dev(&bfs(s.vec("output_norm.weight", DIM)?))?,
            head: head(&s.mat("output.weight", DIM, VOCAB, &head_rows(c), 0, DIM)?)?,
            tokens: dev(&Vocab::get().token[c].iter().map(|&t| t as i32).collect::<Vec<_>>())?,
        })
    }
}

/// Where the other card's addends arrive: this card's memory over NVLink, else the host's.
enum Rx {
    Card(DeviceBuffer<i32>),
    Host(PinnedHost<i32>),
}
impl Rx {
    fn ptr(&mut self) -> *mut f32 {
        match self {
            Rx::Card(b) => b.as_mut_ptr().cast(),
            Rx::Host(b) => b.as_mut_slice().as_mut_ptr().cast(),
        }
    }
}
/// One card's part of a conversation: recurrence states (a bank per row) and attention caches, and the buffers a window passes through.
struct Side {
    /// no other conversation's memory has or had this number
    id: u64,
    /// the experts' branch of a window's graph starts and ends here
    fork: [cu::Event; 4],
    /// says which call's experts are summed (`k::open`)
    gate: DeviceBuffer<i32>,
    gdp: Vec<Option<(Fb, Fb)>>,
    /// the blocks', then the drafter's
    dsa: Vec<Option<(Cache, Cache, Cache)>>,
    /// see `INTS`
    step: DeviceBuffer<i32>,
    h: Fb,
    x: Fb,
    /// a product's inputs in the order the kernel for many rows takes them
    wide_x: DeviceBuffer<u32>,
    /// the same two for the experts' branch
    xm: Fb,
    wide_m: DeviceBuffer<u32>,
    wide_q: DeviceBuffer<u32>,
    u: Fb,
    o: Fb,
    part: Fb,
    /// the window's addends on their way out of the kernels that make them, places as in `rx` (`k::product_xwrite`)
    own: DeviceBuffer<i32>,
    rx: Rx,
    logit: Fb,
    w: Fb,
    lat: Fb,
    slot: DeviceBuffer<i32>,
    ea: Fb,
    ep: Fb,
    ye: Fb,
    yn: Fb,
    r: Fb,
    iq: Fb,
    iw: Fb,
    score: Fb,
    sel: DeviceBuffer<i32>,
    aw: Fb,
    ap: Fb,
    head: Fb,
    wide: Fb,
    most: DeviceBuffer<i32>,
    best: Fb,
    /// likely tokens after each pass of the drafter, as `k::best` writes them
    list_h: PinnedHost<f32>,
    /// `k::topk`: scratch, rows with a NaN, the lists
    top_ws: DeviceBuffer<i32>,
    top_bad: DeviceBuffer<i32>,
    top_bad_h: PinnedHost<i32>,
    top_v: PinnedHost<f32>,
    top_i: PinnedHost<i32>,
    /// the window's last hidden states, as the head and the drafter read them; the drafter's residual and its last hidden state
    fin: Fb,
    dr: Fb,
    dh: Fb,
    head_h: Reused,
    taps_h: PinnedHost<f32>,
}
/// What a captured graph does, at positions below `bound`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Key {
    /// pass `p` of the drafter: the first catches up on `pairs` rows, the others read one draft; `next`: it makes one; `list`: the host chooses it (`Choose`)
    Draft { bound: usize, p: usize, pairs: usize, next: bool, list: bool },
    /// the model over `rows` tokens; with the head, with the logits copied to the host, with taps
    /// `guest`: over rows of a second conversation behind them (NM126): whose memory, `bound`, `rows`
    Model { bound: usize, rows: usize, best: bool, logits: bool, top: usize, taps: bool, guest: Option<(u64, usize, usize)> },
}
impl Key {
    fn bound(&self) -> usize {
        match *self {
            Key::Draft { bound, .. } | Key::Model { bound, .. } => bound,
        }
    }
    fn guest(&self) -> Option<(u64, usize)> {
        if let Key::Model { guest: Some((id, bound, _)), .. } = *self { Some((id, bound)) } else { None }
    }
}
/// What to compute of a window.
#[derive(Clone, Copy, Default)]
pub struct Ask {
    /// tokens to draft behind the given ones
    pub drafts: usize,
    /// the best next token after each row
    pub best: bool,
    /// and all logits
    pub logits: bool,
    /// the most likely tokens after each row, at least this many (at most `TOP_MAX`)
    pub top: usize,
    /// of those only the ones whose logit is at most this far below the best have to be there and exact, 0: all of them (NM122)
    pub within: f32,
}
/// Chooses a draft (NM113): from the drafter's likely tokens (logit, token; largest first) and its probability of the first the token, or none to end the drafts here, and whether
/// another one may follow it.
pub type Choose<'a> = &'a mut dyn FnMut(&[(f32, u32)], f32) -> (Option<u32>, bool);
/// Tokens less likely than the drafter's best by more than e to this are not offered.
const OFFER: f32 = 12.0;
/// Longest list of likely tokens a window returns.
pub const TOP_MAX: usize = 128;
/// The list lengths graphs are captured for.
const TOPS: [usize; 4] = [0, 20, 64, TOP_MAX];
pub struct Window {
    /// the given tokens, then the drafts that seemed likely enough
    pub tokens: Vec<u32>,
    /// as many
    pub rows: usize,
    /// passes of the drafter
    pub passes: usize,
    pub best: Vec<u32>,
    /// [rows][vocabulary]
    pub logits: Vec<f32>,
    /// per row: logits and tokens, largest first
    pub top: Vec<Vec<(f32, u32)>>,
}
impl State {
    /// How sure the drafter was of each draft of the last window.
    pub fn sure(&self) -> &[f32] {
        self.prob_h.as_slice()
    }
}
impl Window {
    /// Of the drafts behind `given` tokens, those the model would have chosen itself.
    pub fn accepted(&self, given: usize) -> usize {
        (given..self.rows).take_while(|&i| self.tokens[i] == self.best[i - 1]).count()
    }
}
pub struct State {
    /// a piece of a prompt that waits between two blocks (`read_part`); first, because it uses what follows until it is dropped
    piece: Option<Box<chunk::Piece>>,
    /// dropped before the buffers they use
    graphs: Vec<(Key, [Graph; 2])>,
    /// views into the loan
    side: [Side; 2],
    loan: Option<tier::Loan>,
    /// pictures of the prompt being read: cell -> the id under which `embed` finds its row
    pics: std::collections::HashMap<usize, u32>,
    /// parked: what each card held; there is no loan then
    aside: Option<[Vec<u8>; 2]>,
    ints: PinnedHost<i32>,
    /// catch-up rows of the running window that mean something
    pairs: usize,
    /// the marks of the drafter's next exchange, a bit a row
    marks: i32,
    /// per MoE call: the routing (`k::told`), the experts' input, the CPU's share; `fed` / `ready`: the number of the window the last two belong to
    told: PinnedHost<u64>,
    lat_h: PinnedHost<f32>,
    miss_h: PinnedHost<f32>,
    fed: PinnedHost<i32>,
    /// inner values of the experts with only W1 in VRAM, of the call that runs (`k::inner`)
    inner_h: Records,
    /// jobs whose records nobody read in this window: to be emptied after it
    unread: Vec<usize>,
    ready: PinnedHost<i32>,
    late: PinnedHost<i32>,
    best_h: PinnedHost<i32>,
    sure_h: PinnedHost<f32>,
    draft_h: PinnedHost<i32>,
    /// how sure the drafter was of each draft
    prob_h: PinnedHost<f32>,
    /// tokens there is room for now, and the most there may ever be (`grow`)
    cap: usize,
    most: usize,
    pub pos: usize,
    seq: i32,
    /// rows of the last window; how many of them count (`None`: not said yet)
    last: Vec<u32>,
    kept: Option<usize>,
    /// rows of the last window
    alive: usize,
    /// see `CUTS`
    pub cuts: [f32; 2],
    /// let the drafter follow the conversation
    pub follow: bool,
    /// the last piece of a prompt that was given up: its tokens, the blocks it had come through
    pub given_up: Option<(usize, usize)>,
    /// experts used / of those computed on the CPU
    pub used: [usize; 3],
    /// seconds spent launching, waiting for routings, computing experts, waiting for the end of windows, on the tier, capturing graphs
    pub time: [f64; 6],
    /// when asked for, per window: rows, then every MoE call's experts (layer * 512 + expert), ten a row; `keep` puts the rows kept in front
    pub trace: Option<Vec<Vec<u16>>>,
    /// the three streams of every row after each block (both cards'), when asked for
    pub taps: Option<Vec<[Vec<f32>; 2]>>,
}
impl State {
    /// The first `n` rows of the last window count, the rest never happened.
    /// The piece that waits: its tokens, the blocks done.
    pub fn reading(&self) -> Option<(usize, usize)> {
        self.piece.as_ref().map(|p| p.done())
    }
    pub fn keep(&mut self, n: usize) {
        assert!(self.kept.is_none() && n >= 1 && n <= self.alive, "keep {n} of {} rows", self.alive);
        self.kept = Some(n);
        self.pos += n;
        if let Some(w) = self.trace.as_mut().and_then(|t| t.last_mut()) {
            w.insert(0, n as u16);
        }
    }
}
/// Memory for the cards' records, freed when no thread of the pool looks at it any more.
struct Records(PinnedHost<u32>, pool::Quiet);
impl std::ops::Deref for Records {
    type Target = PinnedHost<u32>;
    fn deref(&self) -> &PinnedHost<u32> {
        &self.0
    }
}
impl std::ops::DerefMut for Records {
    fn deref_mut(&mut self) -> &mut PinnedHost<u32> {
        &mut self.0
    }
}
impl Drop for Records {
    fn drop(&mut self) {
        self.1.wait();
    }
}
const NO_EXPERT: &str = "a card computed with a slot that holds no expert: its copy had not arrived, or something wrote over it";
fn atom(p: &PinnedHost<i32>, i: usize) -> &AtomicI32 {
    // SAFETY: i is checked by the slice; the cards access the word with plain 32-bit loads and stores
    unsafe { AtomicI32::from_ptr(p.as_slice()[i..].as_ptr() as *mut i32) }
}

/// Zeroed memory on the current card, handed out from the front; `base` 0: only counts.
struct Arena {
    base: usize,
    at: std::cell::Cell<usize>,
    end: usize,
}
impl Arena {
    fn of<T: Copy + Default + PartialEq>(&self, v: T, n: usize) -> R<DeviceBuffer<T>> {
        let at = self.at.get().next_multiple_of(256);
        self.at.set(at + n * std::mem::size_of::<T>());
        if self.at.get() > self.end {
            return Err(format!("a conversation needs more than its {} bytes", self.end));
        }
        // SAFETY: inside the loan the state holds; nothing is read or written when only counting
        let mut b = unsafe { DeviceBuffer::view((self.base + at) as *mut T, n) };
        if self.base != 0 && v != T::default() {
            b.copy_from(&vec![v; n]).map_err(e)?;
        }
        Ok(b)
    }
    fn f(&self, n: usize) -> R<Fb> {
        self.of(0f32, n)
    }
    fn pin<T: Copy>(&self, n: usize) -> R<PinnedHost<T>> {
        PinnedHost::new(if self.base == 0 { 1 } else { n }).map_err(e)
    }
}
/// A large page-locked buffer that another conversation, or this one in its last place, had before: 0.5 ms a MB otherwise, whenever a conversation is made, grows or comes back
/// (NM137). `Nemo::sides` waits for both cards before it hands one out.
struct Reused(Option<PinnedHost<f32>>);
static REUSED: Mutex<Vec<PinnedHost<f32>>> = Mutex::new(vec![]);
impl Reused {
    /// WM_NEMO_REUSED=0: always a new one, as before.
    fn new(n: usize) -> R<Self> {
        let old = REUSED.lock().ok().filter(|_| n > 1 && cu::on("WM_NEMO_REUSED")).and_then(|mut v| Some(v.iter().position(|b| b.as_slice().len() == n)?).map(|i| v.swap_remove(i)));
        Ok(Reused(Some(old.map_or_else(|| PinnedHost::new(n), Ok).map_err(e)?)))
    }
}
impl std::ops::Deref for Reused {
    type Target = PinnedHost<f32>;
    fn deref(&self) -> &PinnedHost<f32> {
        self.0.as_ref().unwrap()
    }
}
impl Drop for Reused {
    fn drop(&mut self) {
        if let (Some(b), Ok(mut v)) = (self.0.take().filter(|b| b.as_slice().len() > 1), REUSED.lock()) {
            if v.len() < 8 {
                v.push(b);
            }
        }
    }
}
/// A card's part of a conversation of `cap` tokens, laid out in `a`.
fn lay(cd: &Card, peer: bool, cap: usize, a: &Arena) -> R<Side> {
    let gdp = |b: &Block| matches!(b.mix, Mix::Gdp { .. });
    let cache = || -> R<Option<(Cache, Cache, Cache)>> { Ok(Some((a.of(0u16, cap * AD)?, a.of(0u16, cap * AD)?, a.of(0u16, cap * ID)?))) };
    static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    Ok(Side {
        id: IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        fork: {
            let ev = || cu::Event::new().map_err(e);
            [ev()?, ev()?, ev()?, ev()?]
        },
        gate: a.of(-1i32, 1)?,
        gdp: cd.blocks.iter().map(|b| if gdp(b) { Ok(Some((a.f(WIN * 3 * CH)?, a.f(WIN * NH * DV * DK)?))) } else { Ok(None) }).collect::<R<_>>()?,
        dsa: cd.blocks.iter().map(|b| if gdp(b) { Ok(None) } else { cache() }).chain(cd.draft.iter().map(|_| cache())).collect::<R<_>>()?,
        step: a.of(0, INTS)?,
        h: a.f(WIN * STREAMS * DIM)?,
        x: a.f(WIN * DIM)?,
        wide_x: a.of(0u32, k::wide_words(WIN))?,
        xm: a.f(WIN * DIM)?,
        wide_m: a.of(0u32, k::wide_words(WIN))?,
        wide_q: a.of(0u32, k::wide_words(WIN))?,
        u: a.f(WIN * (CH + NH * (DV + 1 + HH)).max(NA * AD).max(12288 / 2))?,
        o: a.f(WIN * (NH * DV).max(NA * AD))?,
        part: a.f(WIN * DIM)?,
        own: a.of(-1i32, XSUMS * XSUM)?,
        rx: if peer {
            Rx::Card(a.of(-1, 2 * XCHG)?)
        } else {
            let mut h = a.pin(2 * XCHG)?;
            h.as_mut_slice().fill(-1);
            Rx::Host(h)
        },
        logit: a.f(WIN * EXPERTS)?,
        w: a.f(WIN * TOP)?,
        lat: a.f(WIN * LATENT)?,
        // and the groups of jobs `k::experts` does at once
        slot: a.of(-1, 2 * WIN * TOP)?,
        ea: a.f(WIN * TOP * FF)?,
        ep: a.f(WIN * TOP * 8 * LATENT)?,
        ye: a.f(WIN * LATENT)?,
        yn: a.f(WIN * LATENT)?,
        r: a.f(WIN * DIM)?,
        iq: a.f(WIN * DIM.max(2 * AD + ID))?,
        iw: a.f(WIN * IHEADS)?,
        score: a.f(WIN * (cap.max(DSA_TOPK) + 3))?,
        sel: a.of(0, WIN * DSA_TOPK)?,
        aw: a.f(WIN * NA * DSA_TOPK)?,
        ap: a.f(WIN * NA * PARTS * (AD + 2))?,
        head: a.f(WIN * VOCAB / 2)?,
        wide: a.f(WIN * VOCAB / 2)?,
        most: a.of(0, k::MOST)?,
        list_h: a.pin(DRAFTS * 4 * k::RUNS)?,
        top_ws: a.of(0, cu::topk_ws_len(WIN))?,
        top_bad: a.of(0, WIN)?,
        top_bad_h: a.pin(WIN)?,
        top_v: a.pin(WIN * TOP_MAX)?,
        top_i: a.pin(WIN * TOP_MAX)?,
        best: a.f(WIN * 4 * 64)?,
        fin: a.f(WIN * DIM)?,
        dr: a.f(WIN * DIM)?,
        dh: a.f(DIM)?,
        head_h: Reused::new(if a.base == 0 { 1 } else { WIN * VOCAB / 2 })?,
        // made when somebody asks for them (`State::taps`)
        taps_h: a.pin(1)?,
    })
}
fn state_slots(cards: &[Card; 2], peer: bool, cap: usize) -> R<usize> {
    let a = Arena { base: 0, at: Default::default(), end: usize::MAX };
    lay(&cards[0], peer, cap, &a)?;
    let n = a.at.get();
    a.at.set(0);
    lay(&cards[1], peer, cap, &a)?;
    Ok(n.max(a.at.get()).div_ceil(k::slot_bytes(FF)))
}
impl<'a> Nemo<'a> {
    /// `cap`: the longest conversation to leave room for. `uses`: what `uses()` returned in an earlier run, to start with the right experts in VRAM (may be empty).
    pub fn load(files: &'a [GgufFile], devs: [i32; 2], cap: usize, uses: &[f32]) -> R<Self> {
        let s = Src(files);
        if files.iter().find_map(|f| f.meta_str("general.architecture")) != Some("nemochonk") {
            return Err("not a nemochonk GGUF".into());
        }
        if files.iter().any(|f| f.metadata.contains_key("nemochonk.ssm.decay_lower_bound")) {
            return Err("nemochonk.ssm.decay_lower_bound is not supported".into());
        }
        cu::main_first();
        cu::set_device(devs[0]).map_err(e)?;
        let peer = cu::peer_link(devs).map_err(e)?;
        let cards = Card::both(&s, devs)?;
        let mut moe: Vec<usize> = (0..BLOCKS).filter(|&b| cards[0].blocks[b].ffn.as_ref().is_some_and(|f| f.moe.is_some())).collect();
        // the drafter's experts live in the same pool, behind the model's layers
        if cards[0].draft.is_some() {
            moe.push(DRAFTER);
        }
        let sb = k::slot_bytes(FF);
        // the longest conversation's memory lies behind the experts; what it does not need yet holds experts too
        let extra = state_slots(&cards, peer, cap)?;
        let mut slots = moe.len() * EXPERTS;
        // WM_NEMO_CARD_MIB: as if the cards had this much memory
        let card = std::env::var("WM_NEMO_CARD_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v << 20);
        for d in devs {
            cu::set_device(d).map_err(e)?;
            let (free, total) = cu::mem_info();
            slots = slots.min((free.saturating_sub(card.map_or(0, |c| total.saturating_sub(c)) + margin()) / sb).saturating_sub(extra));
        }
        if let Some(n) = std::env::var("WM_NEMO_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
            slots = slots.min(n);
        }
        // the first conversation's memory lies behind the experts, who have the use of it until it is that long
        let first = state_slots(&cards, peer, roomy(0, cap))?;
        let start = (slots + extra - first).min(moe.len() * EXPERTS);
        let mut tier = tier::Tier::load(&s, &moe, devs, start, slots + extra - start, uses)?;
        let mut on = |c: usize| { cu::set_device(devs[c]).map_err(e)?; dev(tier.table()) };
        let tables = [on(0)?, on(1)?];
        let pool = [tier.vram[0].as_ptr() as usize, tier.vram[1].as_ptr() as usize];
        let quiet = tier.cpu.quiet();
        let (raw, ty, _) = s.raw("token_embd.weight")?;
        if ty != BF16 {
            return Err("token_embd.weight: not BF16".into());
        }
        // behind the vocabulary: the rows of pictures (`set_images`)
        let mut emb = PinnedHost::new((VOCAB + PICTURE_ROWS) * DIM).map_err(e)?;
        emb.as_mut_slice().iter_mut().zip(raw.chunks_exact(2)).for_each(|(o, b)| *o = u16::from_le_bytes([b[0], b[1]]));
        Card::share(&cards, devs, peer)?;
        let names = Mutex::new(names::Names::new(cards[0].head.extra())?);
        if cu::on("WM_NEMO_SPARE") {
            // a conversation keeps up to 7 checkpoints (`ckpt_evict`), and one more is made before one goes
            let len = |c: usize| cards[c].blocks.iter().filter(|b| matches!(b.mix, Mix::Gdp { .. })).count() * (3 * CH + NH * DV * DK) + WIN * DIM;
            crate::tp::stock_pins([len(0), len(1)], 8)?;
        }
        let ballast = |c: usize| { cu::set_device(devs[c]).map_err(e)?; k::Ballast::wanted().map_err(e) };
        let ballast = [ballast(0)?, ballast(1)?];
        Ok(Nemo { picture_next: Mutex::new(0), _files: files, ferry: talk::Ferry::new()?, ballast, kit: Mutex::new(vec![]), names, emb, devs, cap, peer, cards, moe, tables, tier: Mutex::new(tier), second: Launcher::new(devs[1]), pool, quiet, slots, fork: cu::turing("WM_NEMO_FORK") })
    }
    /// Loads everything but the experts again, after a setting that changes the matrices. Needs room for a second copy; conversations from before must be gone.
    pub fn reload(&mut self) -> R<()> {
        self.cards = Card::both(&Src(self._files), self.devs)?;
        Card::share(&self.cards, self.devs, self.peer)?;
        self.names = Mutex::new(names::Names::new(self.cards[0].head.extra())?);
        Ok(())
    }
    pub fn describe(&self) -> String {
        format!("NemoChonk on cards {:?}, {}; {} of {} experts in VRAM", self.devs, if self.peer { "NVLink" } else { "exchange through the host" }, self.slots, self.moe.len() * EXPERTS)
    }
    /// Slots a conversation with room for `cap` tokens takes on each card.
    pub fn state_slots(&self, cap: usize) -> R<usize> {
        state_slots(&self.cards, self.peer, cap)
    }
    /// Memory for a conversation, from the experts' slots: empty, as `new_state` leaves it.
    fn sides(&self, cap: usize) -> R<([Side; 2], tier::Loan)> {
        let loan = self.tier.lock().unwrap().lend(self.state_slots(cap)?, true)?;
        let bytes = loan.at.1 * (k::slot_bytes(FF) / 2);
        let side = |c: usize| -> R<Side> {
            cu::set_device(self.devs[c]).map_err(e)?;
            let base = self.pool[c] + loan.at.0 * (k::slot_bytes(FF) / 2);
            // SAFETY: the loan's places on this card
            unsafe { DeviceBuffer::<u8>::view(base as *mut u8, bytes) }.zero_async().map_err(e)?;
            let s = lay(&self.cards[c], self.peer, cap, &Arena { base, at: Default::default(), end: bytes })?;
            cu::stream_synchronize().map_err(e)?;
            Ok(s)
        };
        let two = [side(0)?, side(1)?];
        Ok((two, loan))
    }
    /// An empty conversation of up to `most` tokens. It takes room for few and grows (`grow`): what it does not need holds experts.
    /// Pictures of the prompt about to be read (None: none). Their rows go behind the vocabulary of the embedding table, and a picture cell's token is read from there; everything else, the
    /// ids the engine and the server keep included, stays as with text. The table's picture part is a ring: a conversation needs its rows only while its prompt is read.
    pub fn set_images(&self, st: &mut State, img: Option<crate::tp::ImgRows>) -> R<()> {
        st.pics.clear();
        let Some(img) = img else { return Ok(()) };
        if img.d != DIM {
            return Err(format!("pictures of width {}, the model's is {DIM}", img.d));
        }
        let rows = img.rows.len() / DIM;
        if rows > PICTURE_ROWS {
            return Err(format!("the prompt's pictures have {rows} rows, at most {PICTURE_ROWS} are taken"));
        }
        let mut next = self.picture_next.lock().unwrap();
        if *next + rows > PICTURE_ROWS {
            *next = 0;
        }
        // SAFETY: `emb` holds PICTURE_ROWS rows behind the vocabulary; only this function writes there, one caller at a time (the lock), and no card reads a slot that no prompt names
        let at = unsafe { std::slice::from_raw_parts_mut((self.emb.as_slice().as_ptr() as *mut u16).add((VOCAB + *next) * DIM), rows * DIM) };
        at.iter_mut().zip(&img.rows).for_each(|(o, &v)| *o = (rf::bf(v).to_bits() >> 16) as u16);
        st.pics = img.cells.iter().map(|(&cell, &row)| (cell, (VOCAB + *next + row) as u32)).collect();
        *next += rows;
        Ok(())
    }
    pub fn new_state(&self, most: usize) -> R<State> {
        let cap = roomy(0, most);
        let (side, loan) = self.sides(cap)?;
        let flags = |n: usize| -> R<PinnedHost<i32>> {
            let mut h = PinnedHost::new(n).map_err(e)?;
            h.as_mut_slice().fill(0);
            Ok(h)
        };
        let m = self.moe.len() + DRAFTS;
        let host = |n: usize| PinnedHost::new(n).map_err(e);
        Ok(State { pics: Default::default(), 
            piece: None,
            graphs: vec![],
            side,
            loan: Some(loan),
            aside: None,
            ints: flags(INTS)?,
            pairs: 0,
            marks: 0,
            told: {
                let mut h = PinnedHost::new(m * WIN * TOP).map_err(e)?;
                h.as_mut_slice().fill(0);
                h
            },
            lat_h: host(m * WIN * LATENT)?,
            miss_h: host(m * WIN * LATENT)?,
            fed: flags(m)?,
            inner_h: {
                let mut h = PinnedHost::new(WIN * TOP * k::RECORDS * k::RECORD).map_err(e)?;
                h.as_mut_slice().fill(!0);
                Records(h, self.quiet.clone())
            },
            unread: vec![],
            ready: flags(m)?,
            late: flags(1)?,
            best_h: flags(WIN)?,
            sure_h: host(WIN)?,
            draft_h: flags(WIN)?,
            prob_h: host(WIN)?,
            alive: 0,
            cuts: std::env::var("WM_NEMO_CUTS").ok().and_then(|v| { let v: Vec<f32> = v.split([',', ':']).filter_map(|x| x.parse().ok()).collect(); v.try_into().ok() }).unwrap_or(CUTS),
            cap,
            most,
            pos: 0,
            seq: 0,
            last: vec![],
            kept: Some(0),
            follow: self.cards[0].draft.is_some(),
            given_up: None,
            used: [0; 3],
            time: [0.0; 6],
            trace: None,
            taps: None,
        })
    }
    /// Experts copied into VRAM since loading.
    pub fn copies(&self) -> usize {
        self.tier.lock().unwrap().copies
    }
    pub fn uses(&self) -> Vec<f32> {
        self.tier.lock().unwrap().uses()
    }
    /// Comparisons: the experts as after loading with these uses. No conversation may be there.
    pub fn restart(&self, uses: &[f32]) -> R<()> {
        self.tier.lock().unwrap().restart(uses)
    }
    pub fn tune(&self, hl: f64, gain: f64, spare: usize, first: f64) {
        self.tier.lock().unwrap().tune(hl, gain, spare, first)
    }
    /// From now on at most `n` experts in VRAM.
    pub fn limit(&mut self, n: usize) -> R<()> {
        self.slots = self.slots.min(n);
        self.tier.lock().unwrap().limit(self.slots + self.state_slots(self.cap)?)
    }
    /// Experts that would fit on cards of `mib` MiB.
    pub fn slots_for(&self, mib: usize) -> R<usize> {
        let mut n = self.slots;
        for c in 0..2 {
            self.on(c)?;
            let (free, total) = cu::mem_info();
            // free now + this pool = free before it was made
            let extra = self.state_slots(self.cap)?;
            n = n.min(((free + (self.slots + extra) * k::slot_bytes(FF)).saturating_sub(total.saturating_sub(mib << 20) + margin()) / k::slot_bytes(FF)).saturating_sub(extra));
        }
        Ok(n)
    }
    fn on(&self, c: usize) -> R<()> {
        cu::set_device(self.devs[c]).map_err(e)
    }
    /// Room for this many tokens was left when loading.
    pub fn cap(&self) -> usize {
        self.cap
    }
    /// Tests: what makes both cards measure like smaller ones, until dropped or for `ms`.
    fn weigh(&self, ms: i64) -> R<[Option<k::Weight<'_>>; 2]> {
        let on = |c: usize| self.ballast[c].as_ref().map(|b| self.on(c).and_then(|_| b.hold(ms).map_err(e))).transpose();
        let w = [on(0)?, on(1)?];
        w.iter().flatten().for_each(|w| w.settle());
        Ok(w)
    }
    /// The model's MoE layers, without the drafter's.
    fn layers(&self) -> usize {
        self.moe.len() - self.cards[0].draft.is_some() as usize
    }
    /// The graph of card `c`: every kernel of a window.
    fn capture(&self, st: &mut State, c: usize, key: Key, guest: Option<&[Part; 2]>) -> R<Graph> {
        self.on(c)?;
        let table = self.tables[c].as_ptr();
        cu::capture_begin().map_err(e)?;
        // SAFETY: all buffers belong to the engine or the state, which keep them as long as the graph; the sizes are the kernels'
        let r = unsafe {
            match key {
                Key::Draft { bound, p, pairs, next, list } => Pass::new(self, st, c, bound, table, Some(p)).pass(st, p, pairs, next, list),
                Key::Model { bound, rows, best, logits, top, taps, .. } => Pass::new(self, st, c, bound, table, None).body(st, rows, best, logits, top, taps, guest.map(|g| &g[c])),
            }
        };
        // every stream has to join before a capture ends
        let join = |f: &[cu::Event; 4]| {
            cu::set_front(true);
            let r = f[3].record();
            cu::set_front(false);
            r.and_then(|_| f[3].wait()).and_then(|_| f[1].wait())
        };
        let r = r.and_then(|_| if self.fork { join(&st.side[c].fork).map_err(e) } else { Ok(()) });
        let g = cu::capture_end().map_err(e);
        r?;
        g
    }
    /// The host's part of MoE call `i` of the running window (layer `m`, `rows` rows of which the first `live` mean something): follow its routing, compute what has no slot.
    fn call(&self, st: &mut State, tier: &mut tier::Tier, (i, m): (usize, usize), rows: usize, live: usize) -> R<()> {
        let t0 = Instant::now();
        let (seq, words) = (st.seq, mp(&st.told, i * WIN * TOP) as *const u64);
        let wait = |ready: &dyn Fn() -> bool, what: &str| -> R<()> {
            let mut n = 0u32;
            while !ready() {
                std::hint::spin_loop();
                n += 1;
                if n % 65536 == 0 && t0.elapsed().as_secs() >= 5 {
                    return Err(format!("no {what} from MoE call {i} within 5 s"));
                }
            }
            Ok(())
        };
        // SAFETY: a card writes each word with one store
        let word = |j: usize| k::told(unsafe { words.add(j).read_volatile() }, seq);
        tier.cpu.free();
        wait(&|| (0..rows * TOP).all(|j| word(j).is_some()), "routing")?;
        let t1 = Instant::now();
        let mut ex: Vec<pool::Use> = vec![];
        let mut cold = vec![];
        let mut waits = false;
        for j in 0..rows * TOP {
            let (x, w) = word(j).map(|(x, w)| (m * EXPERTS + x, w)).unwrap();
            if j >= live * TOP {
                let s = tier.slot(x);
                waits |= s < 0;
                if s < 0 && s != -1 {
                    st.unread.push(j);
                }
                continue;
            }
            if let Some(t) = st.trace.as_mut().and_then(|t| t.last_mut()) {
                t.push(x as u16);
            }
            let s = tier.used(x);
            if s < 0 {
                let half = s != -1;
                st.used[1 + half as usize] += 1;
                ex.push((tier.ram(x), w, j / TOP, if half { mp(&st.inner_h, j * k::RECORDS * k::RECORD) } else { null_mut() }));
                cold.push(x);
            }
        }
        if !ex.is_empty() || waits {
            let at = i * WIN * LATENT;
            let miss = &mut st.miss_h.as_mut_slice()[at..][..rows * LATENT];
            miss.fill(0.0);
            if ex.iter().any(|e| e.3.is_null()) {
                wait(&|| atom(&st.fed, i).load(Acquire) == seq, "input of experts")?;
            }
            if !ex.is_empty() && !unsafe { tier.cpu.mixed(&ex, k::tag(st.seq, i), &st.lat_h.as_slice()[at..][..live * LATENT], &mut miss[..live * LATENT]) } {
                return Err(format!("no inner values from MoE call {i}"));
            }
            atom(&st.ready, i).store(st.seq, Release);
            cold.iter().for_each(|&x| tier.promote(x));
        }
        st.used[0] += live * TOP;
        st.time[1] += (t1 - t0).as_secs_f64();
        st.time[2] += t1.elapsed().as_secs_f64();
        Ok(())
    }
    /// Starts the graph for `key` on both cards, behind what they do already.
    fn launch(&self, st: &mut State, tier: &mut tier::Tier, key: Key, guest: Option<&[Part; 2]>) -> R<()> {
        let t0 = Instant::now();
        let new = tier.changes();
        if !new.0.is_empty() {
            for c in 0..2 {
                self.on(c)?;
                // SAFETY: the table has a word for every expert; no window runs, the next one's graph comes behind this on the same stream
                unsafe { k::patch(self.tables[c].as_ptr() as *mut i32, new.0.as_ptr(), new.1.as_ptr(), new.0.len() as i32).map_err(e)? };
            }
        }
        if !st.graphs.iter().any(|g| g.0 == key) {
            st.graphs.retain(|g| g.0.bound() == key.bound() && (g.0.guest().is_none() || key.guest().is_none() || g.0.guest() == key.guest()));
            let both = |st: &mut State| -> R<[Graph; 2]> { Ok([self.capture(st, 0, key, guest)?, self.capture(st, 1, key, guest)?]) };
            let g = match both(st) {
                Err(m) if !st.graphs.is_empty() => {
                    // UR5K-18: the cards are full. The conversation's other graphs give their memory back; they are captured again when they are needed
                    eprintln!("[nemo] {m}: {} captured windows dropped to make room", st.graphs.len());
                    st.graphs.clear();
                    both(st)?
                }
                g => g?,
            };
            st.graphs.push((key, g));
            cu::mem_log(&format!("{} graphs, {key:?}", st.graphs.len()), &self.devs);
        }
        let t1 = Instant::now();
        let g = &st.graphs.iter().find(|g| g.0 == key).unwrap().1;
        // the cards wait for each other from the start
        self.second.go(&g[1]);
        self.on(0)?;
        let first = g[0].launch().map_err(e);
        if self.second.done(&g[1])? {
            self.on(0)?;
        }
        st.time[0] += t1.elapsed().as_secs_f64();
        st.time[5] += (t1 - t0).as_secs_f64();
        first
    }
    /// The drafter catches up on `pairs` rows (`fill` with those that mean nothing) and drafts at most `most` tokens behind the window's only given one, as many as seem worth a
    /// row or as `by` says, which then chooses them; returns how many, and how many passes it took.
    fn drafts(&self, st: &mut State, tier: &mut tier::Tier, bound: usize, (pairs, fill): (usize, usize), most: usize, names: &names::Names, mut by: Option<Choose>) -> R<(usize, usize)> {
        let (mut n, mut ran, mut all) = (0, 0, 1.0);
        for p in 0..most.max(1) {
            ran += 1;
            st.prob_h.as_mut_slice()[p] = -1.0;
            let (rows, live) = if p == 0 { (fill, pairs) } else { (1, 1) };
            self.launch(st, tier, Key::Draft { bound, p, pairs: rows, next: most > 0, list: by.is_some() }, None)?;
            st.marks ^= (1 << rows) - 1;
            self.call(st, tier, (p, self.layers()), rows, live)?;
            if most == 0 {
                break;
            }
            let t0 = Instant::now();
            let mut n0 = 0u32;
            // SAFETY: the card writes the word with one 32-bit store, after the token
            let q = loop {
                let q = unsafe { mp(&st.prob_h, p).read_volatile() };
                if q != -1.0 {
                    break q;
                }
                std::hint::spin_loop();
                n0 += 1;
                if n0 % 65536 == 0 && t0.elapsed().as_secs() >= 5 {
                    return Err(format!("no draft from pass {p} within 5 s"));
                }
            };
            std::sync::atomic::fence(Acquire);
            st.time[1] += t0.elapsed().as_secs_f64();
            if let Some(by) = &mut by {
                let list = self.choices(st, p, names)?;
                let (Some(t), more) = (if list.is_empty() { (None, false) } else { by(&list, q) }) else { break };
                // where the next pass and the window read it
                st.draft_h.as_mut_slice()[p] = t as i32;
                st.ints.as_mut_slice()[TOKENS + 1 + p] = t as i32;
                n = p + 1;
                if !more {
                    break;
                }
                continue;
            }
            all *= q;
            // also ends here when `q` is not a number
            if !(all >= st.cuts[0]) {
                break;
            }
            n = p + 1;
            if all < st.cuts[1] {
                break;
            }
        }
        Ok((n, ran))
    }
    /// The drafter's likely tokens after its pass `p`: the best two of each run of both cards' scores, largest first.
    fn choices(&self, st: &State, p: usize, names: &names::Names) -> R<Vec<(f32, u32)>> {
        let (mut v, since) = (Vec::with_capacity(4 * k::RUNS), Instant::now());
        for c in 0..2 {
            let (at, extra) = (mp(&st.side[c].list_h, p * 4 * k::RUNS) as *const u32, self.cards[c].head.extra());
            let token = |i: usize| if i < extra { names.token(c, i) } else { Vocab::get().token[c][i - extra] };
            for r in 0..k::RUNS {
                // SAFETY: inside the list. A card writes a run's four words at once, the last one says for which window
                let word = |i: usize| unsafe { at.add(4 * r + i).read_volatile() };
                let mut n = 0u32;
                while word(3) != st.seq as u32 {
                    std::hint::spin_loop();
                    n += 1;
                    if n % 65536 == 0 && since.elapsed().as_secs() >= 5 {
                        return Err(format!("no likely tokens from pass {p} on card {c} within 5 s"));
                    }
                }
                std::sync::atomic::fence(Acquire);
                let places = word(2) as usize;
                v.extend([(f32::from_bits(word(0)), token(places & 0xffff)), (f32::from_bits(word(1)), token(places >> 16))]);
            }
        }
        let best = v.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.0));
        v.retain(|x| x.0 >= best - OFFER);
        v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        Ok(v)
    }
    /// Feed one token; its logits when `head` (else empty).
    pub fn forward(&self, st: &mut State, token: u32, head: bool) -> R<Vec<f32>> {
        let w = self.window(st, &[token], Ask { logits: head, ..Ask::default() })?;
        st.keep(1);
        Ok(w.logits)
    }
    /// Feed `given` tokens and as many drafts behind them as asked for (fewer when the drafter has nothing to go on or the conversation is nearly full), at most
    /// `WIN` in all. `State::keep` must follow.
    pub fn window(&self, st: &mut State, given: &[u32], ask: Ask) -> R<Window> {
        self.window_by(st, given, ask, None)
    }
    /// The same with drafts that `by` chooses.
    pub fn window_by(&self, st: &mut State, given: &[u32], ask: Ask, by: Option<Choose>) -> R<Window> {
        Ok(self.windows(Turn { st, given, ask, by }, None)?.0)
    }
    /// What a turn's graphs start from, for up to `room` rows.
    fn begin(&self, t: &mut Turn, room: usize) -> R<Begun> {
        let (st, given) = (&mut *t.st, t.given);
        let kept = st.kept.ok_or("the last window's rows were not kept or dropped")?;
        if given.is_empty() || given.len() > room || st.pos + given.len() > st.cap || given.iter().any(|&t| t as usize >= VOCAB) {
            return Err(format!("{} tokens at position {} of {}", given.len(), st.pos, st.cap));
        }
        let pairs = if st.follow && self.cards[0].draft.is_some() { kept } else { 0 };
        let most = if pairs > 0 { t.ask.drafts.min(DRAFTS).min(room - given.len()).min(st.cap - st.pos - given.len()) } else { 0 };
        // a draft follows the window's first token
        if most > 0 && given.len() != 1 {
            return Err("drafts follow a single token".into());
        }
        let top = TOPS.into_iter().find(|&n| n >= t.ask.top).ok_or("too many likely tokens asked for")?;
        let fill = CATCH[(most == 0) as usize].iter().copied().find(|&n| n >= pairs).filter(|&n| pairs > 0 && st.pos - pairs + n <= st.cap).unwrap_or(pairs);
        st.pairs = pairs;
        let n = (st.pos + given.len() + most).max(st.pos - pairs + fill);
        // the kernels stop at the last token; the graphs last until the conversation's memory moves (NM103)
        let bound = if n <= DSA_TOPK { n.next_multiple_of(1024).min(st.cap.max(n)) } else if coarse() { st.cap.max(n) } else { n.next_multiple_of(4096).min(st.cap.max(n)) };
        st.seq = st.seq % i32::MAX + 1;
        let v = st.ints.as_mut_slice();
        v[..3].copy_from_slice(&[st.pos as i32, st.seq, kept.max(1) as i32 - 1]);
        let mut marks = st.marks;
        for p in 0..DRAFTS {
            v[3 * (p + 1)..][..3].copy_from_slice(&[if p == 0 { st.pos - pairs } else { st.pos + p - 1 } as i32, st.seq, marks]);
            marks ^= (1 << if p == 0 { fill } else { 1 }) - 1;
        }
        // the drafter's rows: hidden state of token i with token i + 1
        for (r, o) in v[PAIRS..][..pairs].iter_mut().enumerate() {
            *o = *st.last.get(r + 1).filter(|_| r + 1 < pairs).unwrap_or(&given[0]) as i32;
        }
        v[PAIRS + pairs..TOKENS].fill(0);
        v[PICK] = pairs.max(1) as i32 - 1;
        v[WITHIN] = if t.ask.within > 0.0 { t.ask.within } else { f32::INFINITY }.to_bits() as i32;
        v[TOKENS..].iter_mut().zip(given).enumerate().for_each(|(i, (o, &t))| *o = vid(&st.pics, st.pos + i, t));
        if let Some(t) = &mut st.trace {
            t.push(vec![]);
        }
        Ok(Begun { pairs, fill, most, bound, top, tokens: given.to_vec(), passes: 0 })
    }
    /// The turn's drafts, behind its given token; `room` rows in all.
    fn draft_for(&self, t: &mut Turn, b: &mut Begun, tier: &mut tier::Tier, names: &names::Names, room: usize) -> R<()> {
        if b.pairs > 0 {
            let (n, passes) = self.drafts(t.st, tier, b.bound, (b.pairs, b.fill), b.most.min(room - b.tokens.len()), names, t.by.take())?;
            b.passes = passes;
            b.tokens.extend(t.st.draft_h.as_slice()[..n].iter().map(|&t| t as u32));
            tier.more(n);
        }
        Ok(())
    }
    /// A window of one conversation, or of two at once (NM126), of at most `JOINT` rows then: every product, expert and exchange takes the rows of both, only recurrences and attention
    /// look at each one's own memory. `State::keep` must follow for both.
    pub fn windows(&self, mut a: Turn, mut b: Option<Turn>) -> R<(Window, Option<Window>)> {
        let ready = |st: &mut State| self.unpark(st).and_then(|_| self.grow(st, st.pos + WIN));
        ready(a.st)?;
        b.as_mut().map_or(Ok(()), |b| ready(b.st))?;
        if b.as_ref().is_some_and(|b| a.given.len() + b.given.len() > JOINT || [&*a.st, &*b.st].iter().any(|s| s.trace.is_some() || s.taps.is_some())) {
            return Err("these two conversations do not fit into one window".into());
        }
        let mut tier = self.tier.lock().unwrap();
        let tier = &mut *tier;
        let t0 = Instant::now();
        tier.tick(a.given.len() + b.as_ref().map_or(0, |b| b.given.len()))?;
        // the second one keeps its given rows whatever the first drafts
        let mut x = self.begin(&mut a, b.as_ref().map_or(WIN, |b| JOINT - b.given.len()))?;
        let mut y = match &mut b {
            Some(b) => Some(self.begin(b, JOINT - a.given.len())?),
            None => None,
        };
        let t1 = Instant::now();
        let mut names = self.names.lock().unwrap();
        names.see(a.given);
        b.iter().for_each(|b| names.see(b.given));
        let weights = self.weigh(100)?;
        let top = x.top.max(y.as_ref().map_or(0, |y| y.top));
        let ran = (|| {
            if x.most > 0 || y.as_ref().is_some_and(|y| y.most > 0) {
                for c in 0..2 {
                    let (at, n) = names.due(c);
                    if n > 0 {
                        self.on(c)?;
                        // SAFETY: the list stays as it is until the next window, and this one ends with both cards idle
                        unsafe { self.cards[c].head.copy(at, n).map_err(e)? };
                    }
                }
            }
            self.draft_for(&mut a, &mut x, tier, &names, b.as_ref().map_or(WIN, |b| JOINT - b.given.len()))?;
            let rows = x.tokens.len();
            let (mut all, mut guest, mut ask) = (rows, None, a.ask);
            let mut key = None;
            if let (Some(b), Some(y)) = (&mut b, &mut y) {
                self.draft_for(b, y, tier, &names, JOINT - rows)?;
                let n = y.tokens.len();
                all += n;
                let at = b.st.ints.as_slice();
                let start = [at[0], 0, at[2]];
                let v = a.st.ints.as_mut_slice();
                v[GUEST..][..3].copy_from_slice(&start);
                v[TOKENS + rows..].iter_mut().zip(&y.tokens).enumerate().for_each(|(i, (o, &t))| *o = vid(&b.st.pics, b.st.pos + i, t));
                (ask.best, ask.logits) = (ask.best || b.ask.best, ask.logits || b.ask.logits);
                // lists as deep as either wants them
                let within = if a.ask.top == 0 { b.ask.within } else if b.ask.top == 0 { a.ask.within } else if a.ask.within > 0.0 && b.ask.within > 0.0 { a.ask.within.max(b.ask.within) } else { 0.0 };
                v[WITHIN] = if within > 0.0 { within } else { f32::INFINITY }.to_bits() as i32;
                let part = |c: usize, st: &mut State| {
                    // SAFETY: inside the ints
                    let step = unsafe { a.st.side[c].step.as_ptr().add(GUEST) };
                    Part::of(&mut st.side[c], st.cap, y.bound, step, rows, n)
                };
                key = Some((b.st.side[0].id, y.bound, n));
                guest = Some([part(0, b.st), part(1, b.st)]);
            }
            let st = &mut *a.st;
            if let Some(w) = st.trace.as_mut().and_then(|t| t.last_mut()) {
                w.insert(0, rows as u16);
            }
            // the model's graph copies these once more; the drafter's have had what they need of them
            let (pics, pos) = (&st.pics, st.pos);
            st.ints.as_mut_slice()[TOKENS..].iter_mut().zip(&x.tokens).enumerate().for_each(|(i, (o, &t))| *o = vid(pics, pos + i, t));
            if st.taps.is_some() {
                for s in st.side.iter_mut().filter(|s| s.taps_h.as_slice().len() == 1) {
                    s.taps_h = PinnedHost::new(BLOCKS * WIN * STREAMS * DIM).map_err(e)?;
                }
            }
            self.launch(st, tier, Key::Model { bound: x.bound, rows, best: ask.best || ask.logits, logits: ask.logits, top, taps: st.taps.is_some(), guest: key }, guest.as_ref())?;
            (0..self.layers()).try_for_each(|m| self.call(st, tier, (DRAFTS + m, m), all, all))
        })();
        let t3 = Instant::now();
        let ask = b.as_ref().map(|b| b.ask);
        let mut both: Vec<&mut State> = std::iter::once(a.st).chain(b.map(|b| b.st)).collect();
        if ran.is_err() {
            // let the cards run to their end
            both.iter().for_each(|st| (0..self.moe.len() + DRAFTS).for_each(|m| atom(&st.ready, m).store(st.seq, Release)));
        }
        tier.rank();
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        drop(weights);
        for st in &mut both {
            while let Some(j) = st.unread.pop() {
                st.inner_h.as_mut_slice()[j * k::RECORDS * k::RECORD..][..k::RECORDS * k::RECORD].fill(!0);
            }
        }
        // what a card gave up waiting for comes before what the host missed: from there on both cards run through and write over what the host still reads
        let late = match both.iter().map(|st| atom(&st.late, 0).load(Acquire)).find(|&l| l != 0).unwrap_or(0) {
            0 => None,
            k::NO_EXPERT => return Err(NO_EXPERT.into()),
            1 => Some("for the other card's values".into()),
            2 => Some("for the CPU's part of an expert".into()),
            n => Some(format!("for its own experts in MoE call {}", n - 16)),
        };
        match (late, ran) {
            (None, ran) => ran?,
            (Some(l), Ok(())) => return Err(format!("a card waited too long {l}")),
            (Some(l), Err(m)) => return Err(format!("a card waited too long {l}; {m}")),
        }
        both[0].time[3] += t3.elapsed().as_secs_f64();
        both[0].time[4] += (t1 - t0).as_secs_f64();
        let rows = x.tokens.len();
        if both[0].taps.is_some() {
            let side = &both[0].side;
            let t = (0..BLOCKS).map(|b| [0, 1].map(|c| side[c].taps_h.as_slice()[b * WIN * STREAMS * DIM..][..rows * STREAMS * DIM].to_vec())).collect();
            both[0].taps = Some(t);
        }
        for (st, tokens) in both.iter_mut().zip(std::iter::once(&x.tokens).chain(y.as_ref().map(|y| &y.tokens))) {
            st.last.clone_from(tokens);
            st.alive = tokens.len();
            st.kept = None;
        }
        let all = rows + y.as_ref().map_or(0, |y| y.tokens.len());
        let (half, st) = (VOCAB / 2, &*both[0]);
        let side = &st.side;
        if top > 0 && side.iter().any(|s| s.top_bad_h.as_slice()[..all].iter().any(|&b| b != 0)) {
            return Err("a logit is not a number".into());
        }
        // `first`: the turn's first row
        let window = |w: Begun, ask: Ask, first: usize| {
            let r = first..first + w.tokens.len();
            Window {
                rows: w.tokens.len(),
                tokens: w.tokens,
                passes: w.passes,
                best: if ask.best || ask.logits { st.best_h.as_slice()[r.clone()].iter().map(|&t| t as u32).collect() } else { vec![] },
                logits: if ask.logits { {
                    r.clone().flat_map(|r| Vocab::get().sort([0, 1].map(|c| &side[c].head_h.as_slice()[r * half..][..half]))).collect()
                } } else { vec![] },
                top: r.filter(|_| w.top > 0).map(|r| {
                    let id = |c: usize, i: usize| Vocab::get().token[c][i];
                    let mut v: Vec<(f32, u32)> = (0..2).flat_map(|c| (r * top..(r + 1) * top).map(move |j| (side[c].top_v.as_slice()[j], id(c, side[c].top_i.as_slice()[j] as usize)))).collect();
                    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    v.truncate(w.top);
                    v
                }).collect(),
            }
        };
        let second = y.zip(ask).map(|(y, ask)| window(y, ask, rows));
        Ok((window(x, a.ask, 0), second))
    }
}
/// One conversation's part in a window: the tokens it is given, what to compute, who chooses its drafts.
pub struct Turn<'s, 'c> {
    pub st: &'s mut State,
    pub given: &'s [u32],
    pub ask: Ask,
    pub by: Option<Choose<'c>>,
}
/// See `Nemo::begin`: the drafter's rows and how many of them a graph takes, drafts at most, the list length its graphs give.
struct Begun {
    pairs: usize,
    fill: usize,
    most: usize,
    bound: usize,
    top: usize,
    tokens: Vec<u32>,
    passes: usize,
}
/// Rows of one conversation in a graph: `t` from row `first` on, at positions below `bound`, and what only they use on a card.
struct Part {
    first: usize,
    t: i32,
    bound: i32,
    stride: i32,
    step: *const i32,
    gdp: Vec<Option<(*mut f32, *mut f32)>>,
    dsa: Vec<Option<(*mut u16, *mut u16, *mut u16)>>,
    iw: *mut f32,
    score: *mut f32,
    aw: *mut f32,
    ap: *mut f32,
    sel: *mut i32,
    tmp: *mut u32,
    fin: *mut f32,
}
impl Part {
    fn of(s: &mut Side, cap: usize, bound: usize, step: *const i32, first: usize, t: usize) -> Self {
        Part {
            first,
            t: t as i32,
            bound: bound as i32,
            stride: cap.max(DSA_TOPK) as i32,
            step,
            gdp: s.gdp.iter_mut().map(|b| b.as_mut().map(|b| (b.0.as_mut_ptr(), b.1.as_mut_ptr()))).collect(),
            dsa: s.dsa.iter_mut().map(|b| b.as_mut().map(|b| (b.0.as_mut_ptr(), b.1.as_mut_ptr(), b.2.as_mut_ptr()))).collect(),
            iw: s.iw.as_mut_ptr(),
            score: s.score.as_mut_ptr(),
            aw: s.aw.as_mut_ptr(),
            ap: s.ap.as_mut_ptr(),
            sel: s.sel.as_mut_ptr(),
            tmp: s.wide_q.as_mut_ptr(),
            fin: s.fin.as_mut_ptr(),
        }
    }
}

/// No gate (`Pass::joined`).
const NONE: (*const i32, *const i32, i32) = (null(), null(), 0);
/// Everything a captured window's launches need of one card.
struct Pass<'a> {
    en: &'a Nemo<'a>,
    c: usize,
    table: *const i32,
    bound: usize,
    /// this card's places for the other one's addends, the other card's for this one's, see `XCHG`
    rx: *mut f32,
    tx: *mut f32,
    late: *mut i32,
    drafter: bool,
    /// exchanges so far: of sums, of latents
    turn: [usize; 2],
    /// MoE calls so far
    call: usize,
    /// the exchange of the latents that comes next, `place`
    lat: (*mut f32, *mut f32, i32),
}
fn mp<T: Copy>(p: &PinnedHost<T>, i: usize) -> *mut T {
    p.as_slice()[i..].as_ptr() as *mut T
}
const D: i32 = DIM as i32;
impl<'a> Pass<'a> {
    /// `pass`: of the drafter; else the model.
    fn new(en: &'a Nemo<'a>, st: &mut State, c: usize, bound: usize, table: *const i32, pass: Option<usize>) -> Self {
        let at = if pass.is_some() { XCHG } else { 0 };
        // SAFETY: each has room for the model's places and the drafter's
        let rx = unsafe { [st.side[0].rx.ptr().add(at), st.side[1].rx.ptr().add(at)] };
        Pass { en, c, table, bound, rx: rx[c], tx: rx[1 - c], late: mp(&st.late, 0), drafter: pass.is_some(), turn: [0; 2], call: pass.unwrap_or(DRAFTS), lat: (null_mut(), null_mut(), 0) }
    }
    /// What reads the streams as block `b` starts: its experts, its mixer; behind the last one the output layer. The exchange before makes these inputs (`k::xwrite`).
    fn starts(&self, st: &mut State, b: usize) -> Vec<k::Next> {
        let (cd, s) = (&self.en.cards[self.c], &mut st.side[self.c]);
        let next = |w: &Fb, norm: &Fb, i: k::In| k::Next { w: w.as_ptr(), norm: norm.as_ptr(), y: i.x, p: i.p };
        let Some(bl) = cd.blocks.get(b) else {
            return vec![next(&cd.head_read, &cd.head_norm, k::In { x: s.fin.as_mut_ptr(), p: null_mut() })];
        };
        let moe = bl.ffn.as_ref().and_then(|f| f.moe.as_ref()).map(|q| next(&q.read, &q.pre, self.to(s.xm.as_mut_ptr(), s.wide_m.as_mut_ptr(), false)));
        let mix = next(&bl.conn.read, &bl.norm, self.to(s.x.as_mut_ptr(), s.wide_x.as_mut_ptr(), matches!(bl.mix, Mix::Dsa { .. })));
        moe.into_iter().chain([mix]).collect()
    }
    /// Whether kernels may run beside each other.
    fn fork(&self) -> bool {
        self.en.fork && cu::capturing()
    }
    /// Where each row's own marks for the exchanges are, if they have such.
    unsafe fn marks(&self, step: *const i32) -> *const i32 {
        if self.drafter { step.add(2) } else { null() }
    }
    /// What the block's last kernel adds to its sums, `s.r`: where it sees that the experts' branch has made it; without one it is made here.
    unsafe fn joined(&mut self, st: &mut State, q: &Moe, step: *const i32, t: i32) -> cu::Result<(*const i32, *const i32, i32)> {
        if self.fork() {
            return Ok((st.side[self.c].gate.as_ptr(), step, self.call as i32 - 1));
        }
        self.gather(st, q, step, t)?;
        Ok(NONE)
    }
    /// The next exchange of sums (or, with `lat`, of latents): its places and its mark.
    fn place(&mut self, lat: bool) -> (*mut f32, *mut f32, i32) {
        let n = self.turn[lat as usize];
        self.turn[lat as usize] += 1;
        let (i, mark) = if self.drafter { (n, 0) } else { (n % 2, n as i32 / 2 % 2) };
        let at = if lat { XSUMS * XSUM + i * XLAT } else { i * XSUM };
        // SAFETY: within the part `new` chose
        unsafe { (self.tx.add(at), self.rx.add(at), mark) }
    }
    /// The place for the best tokens; what is read there is emptied.
    fn last(&self) -> (*mut f32, *mut f32) {
        // SAFETY: as above
        unsafe { (self.tx.add(XCHG - XBEST), self.rx.add(XCHG - XBEST)) }
    }
    /// The routed experts' sum of what this card has, from the rows in `s.xm`. They need nothing of what follows until `gather`, and it nothing of theirs: as a branch of their own
    /// they run while the cards mix and exchange addends (NM59), and so does the routing, a chain of small kernels that mostly wait (NM64).
    unsafe fn experts(&mut self, st: &mut State, q: &Moe, layer: usize, step: *const i32, t: i32) -> cu::Result<()> {
        self.lat = self.place(true);
        let (s, i, (to, _, mark)) = (&mut st.side[self.c], self.call, self.lat);
        let fork = self.fork();
        if fork {
            s.fork[0].record()?;
        }
        let inner = mp(&st.inner_h, 0);
        let r = (|| {
            // the CPU can start once it has the routing and its experts' inner values: that goes before all else
            if fork {
                cu::set_front(true);
                s.fork[0].wait()?;
            }
            k::products((&q.gate, s.logit.as_mut_ptr(), false), (&q.down, s.lat.as_mut_ptr(), true), self.to(s.xm.as_mut_ptr(), s.wide_m.as_mut_ptr(), false), t)?;
            let told = if self.c == 0 { mp(&st.told, i * WIN * TOP) } else { null_mut() };
            k::routes(s.logit.as_ptr(), q.bias.as_ptr(), s.w.as_mut_ptr(), t, s.lat.as_ptr(), step, self.table.add(layer * EXPERTS), s.slot.as_mut_ptr(), told, mp(&st.lat_h, i * WIN * LATENT), mp(&st.fed, i))?;
            if fork {
                s.fork[2].record()?;
            }
            k::ahead(self.en.pool[self.c] as *const u8, s.slot.as_ptr(), s.lat.as_ptr(), s.ea.as_mut_ptr(), FF as i32, t, step, inner, self.c as i32, i as i32)?;
            if fork {
                cu::set_front(false);
                cu::set_side(true);
                s.fork[2].wait()?;
            }
            k::experts(self.en.pool[self.c] as *const u8, s.slot.as_ptr(), s.lat.as_ptr(), s.ea.as_mut_ptr(), s.ep.as_mut_ptr(), FF as i32, t, step, inner, self.c as i32, i as i32, self.late)?;
            k::weigh(s.ep.as_ptr(), s.slot.as_ptr(), s.w.as_ptr(), s.ye.as_mut_ptr(), t, to, mark, self.marks(step))
        })();
        let r = r.and_then(|_| {
            if fork {
                // on to what the block's last kernel adds, which looks at the gate (NM104)
                self.gather(st, q, step, t)?;
                let s = &mut st.side[self.c];
                k::open(s.gate.as_mut_ptr(), step, i as i32)?;
                s.fork[1].record()?;
            }
            Ok(())
        });
        if fork {
            // after an error either may still be on
            cu::set_front(false);
            cu::set_side(false);
        }
        r
    }
    /// Where a kernel puts what the main matrices multiply next: to `x`, or for 8-bit ones to `wide`; `both`: something else reads the plain values too.
    fn to(&self, x: *mut f32, wide: *mut u32, both: bool) -> k::In {
        let p = self.en.cards[self.c].eight;
        k::In { x: if p && !both { null_mut() } else { x }, p: if p { wide } else { null_mut() } }
    }
    unsafe fn gather(&mut self, st: &mut State, q: &Moe, step: *const i32, t: i32) -> cu::Result<()> {
        let ((_, from, mark), i) = (self.lat, self.call);
        self.call += 1;
        let s = &mut st.side[self.c];
        // beside the main stream `wide_x` is not free; the experts have done with `wide_m`
        let y = self.to(s.yn.as_mut_ptr(), if self.fork() { s.wide_m.as_mut_ptr() } else { s.wide_x.as_mut_ptr() }, false);
        k::gather(s.ye.as_ptr(), null_mut(), from, self.late, mark, self.marks(step), s.slot.as_ptr(), step, mp(&st.ready, i), mp(&st.miss_h, i * WIN * LATENT), q.norm.as_ptr(), y.x, y.p, t, EPS)?;
        k::product(&q.up, y, s.r.as_mut_ptr(), DIM, t, true)
    }
    /// Block `b`'s mixer on `i` (attention needs the plain rows too), but for the product that makes the card's addend.
    unsafe fn mixer<'m>(&self, st: &mut State, mix: &'m Mix, b: usize, i: k::In, parts: &[&Part]) -> cu::Result<(&'m Mat, k::In)> {
        let s = &mut st.side[self.c];
        let u = s.u.as_mut_ptr();
        let o = self.to(s.o.as_mut_ptr(), s.wide_x.as_mut_ptr(), true);
        let t = parts.iter().map(|p| p.t).sum::<i32>();
        match mix {
            Mix::Gdp { inp, out, conv, a, dt, norm } => {
                let ld = CH + NH * (DV + 1 + HH);
                k::product(inp, i, u, ld, t, true)?;
                for q in parts {
                    let ((cst, state), u) = (q.gdp[b].unwrap(), u.add(q.first * ld));
                    let (gate, alpha) = (u.add(CH), u.add(CH + NH * DV));
                    k::gdp(u, ld as i32, conv.as_ptr(), cst, alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state, q.step, gate, norm.as_ptr(), o.x, o.p, NH as i32, q.first as i32, q.t, EPS)?;
                }
                Ok((out, o))
            }
            Mix::Dsa { q, kv, out, iq, iwx, kn, qn, tc, fit, .. } => {
                let (iqb, top, ld) = (s.iq.as_mut_ptr(), DSA_TOPK as i32, 2 * AD + ID);
                let sparse = parts.iter().any(|q| q.bound > top);
                k::products((kv, iqb, true), (q, u, true), i, t)?;
                // `i.p` was needed once more, and the experts may still read theirs
                let n = self.to(s.part.as_mut_ptr(), s.wide_q.as_mut_ptr(), false);
                for q in parts {
                    let (keys, vals, ik) = q.dsa[b].unwrap();
                    k::enter(iqb.add(q.first * ld), ld as i32, keys, vals, ik, kn[0].as_ptr(), kn[1].as_ptr(), i.x.add(q.first * DIM), qn[0].as_ptr(), qn[1].as_ptr(), iwx.as_ptr(), n.x, n.p, q.iw, q.step,
                             q.first as i32, q.t, sparse as i32, LN_EPS)?;
                }
                if sparse {
                    k::product(iq, n, iqb, IHEADS * ID, t, true)?;
                }
                for p in parts {
                    let (keys, vals, ik) = p.dsa[b].unwrap();
                    let sel = if p.bound > top {
                        let iqb = iqb.add(p.first * IHEADS * ID);
                        if *tc {
                            k::select_tc(iqb, p.iw, ik, p.score, p.sel, p.step, p.bound, p.t, top, p.tmp, lists(p.aw))?;
                        } else {
                            k::select(iqb, p.iw, ik, p.score, p.stride, p.sel, p.step, p.bound, p.t, top)?;
                        }
                        p.sel as *const i32
                    } else {
                        null()
                    };
                    let u = u.add(p.first * NA * AD);
                    if let &Some((ke, ve)) = fit {
                        k::attn_tc(u, keys, vals, sel, p.ap, PARTS as i32, o.x, o.p, NA as i32, p.step, p.bound, p.first as i32, p.t, top, ke, ve)?;
                    } else {
                        k::attn(u, keys, vals, sel, p.aw, top, p.ap, PARTS as i32, o.x, o.p, NA as i32, p.step, p.bound, p.first as i32, p.t, top)?;
                    }
                }
                Ok((out, o))
            }
        }
    }
    /// The feed-forward matrices on `i`, but for the product that makes the card's addend.
    unsafe fn ffn<'m>(&self, s: &mut Side, up: &Mat, down: &'m Mat, i: k::In, n: i32, t: i32) -> cu::Result<(&'m Mat, k::In)> {
        let u = self.to(s.u.as_mut_ptr(), s.wide_x.as_mut_ptr(), true);
        k::product(up, i, u.x, n as usize, t, true)?;
        k::relu2(u.x, u.p, n, t)?;
        Ok((down, u))
    }
    /// The last product of a mixer or feed-forward, its exchange, what that adds to the streams and what `then` reads. `u`: added too, once `gate` is open.
    unsafe fn close(&mut self, st: &mut State, (m, i): (&Mat, k::In), conn: &Conn, u: *const f32, gate: (*const i32, *const i32, i32), then: &[k::Next], t: i32) -> cu::Result<()> {
        let (to, from, mark) = self.place(false);
        let s = &mut st.side[self.c];
        let (h, part, keep, write) = (s.h.as_mut_ptr(), s.part.as_mut_ptr(), conn.keep.as_ptr(), conn.write.as_ptr());
        if m.eight() && t <= 8 {
            let own = s.own.as_mut_ptr().cast::<f32>().add(to.offset_from(self.tx) as usize);
            return k::product_xwrite(m, i, own, h, to, from, self.late, mark, u, keep, write, then, t, EPS, gate.0, gate.1, gate.2);
        }
        k::product(m, i, part, DIM, t, false)?;
        k::xwrite(h, part, to, from, self.late, mark, u, keep, write, then.as_ptr(), then.len() as i32, t, EPS, gate.0, gate.1, gate.2)
    }
    /// One run of the drafter over `t` pairs (hidden states `h`, tokens `tok`); with `next`, its choice after row `pick` goes there and to the host, with `list` its likely tokens too, to
    /// that place in `list_h`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn draft(&mut self, st: &mut State, step: *const i32, tok: *const i32, h: *const f32, t: i32, pick: *const i32, next: Option<(*mut i32, (*mut i32, *mut f32))>, list: Option<usize>) -> cu::Result<()> {
        let en = self.en;
        let d = en.cards[self.c].draft.as_ref().unwrap();
        let (marks, (to, from, _)) = (step.add(2), self.place(false));
        let s = &mut st.side[self.c];
        let wide = s.wide_x.as_mut_ptr();
        let (part, dr) = (s.part.as_mut_ptr(), s.dr.as_mut_ptr());
        let (i, m, both) = (self.to(s.x.as_mut_ptr(), wide, false), self.to(s.xm.as_mut_ptr(), s.wide_m.as_mut_ptr(), false), self.to(s.x.as_mut_ptr(), wide, true));
        if self.c == 0 {
            k::embed(tok, en.emb.as_slice().as_ptr(), s.u.as_mut_ptr(), 1, t)?;
            k::rms(s.u.as_ptr(), d.enorm.as_ptr(), i.x, i.p, D, t, EPS)?;
        } else {
            k::rms(h, d.hnorm.as_ptr(), i.x, i.p, D, t, EPS)?;
        }
        k::product(&d.eh, i, part, DIM, t, false)?;
        k::xadd(dr, part, to, from, self.late, marks, null(), 1, t, null(), null(), 0)?;
        k::rms(dr, d.moe.pre.as_ptr(), m.x, m.p, D, t, EPS)?;
        self.experts(st, &d.moe, en.layers(), step, t)?;
        k::rms(dr, d.norm.as_ptr(), both.x, both.p, D, t, EPS)?;
        let own = Part::of(&mut st.side[self.c], st.cap, self.bound, step, 0, t as usize);
        let (m, o) = self.mixer(st, &d.mix, BLOCKS, both, &[&own])?;
        k::product(m, o, part, DIM, t, false)?;
        let (to, from, _) = self.place(false);
        k::xadd(dr, part, to, from, self.late, marks, null(), 0, t, null(), null(), 0)?;
        k::rms(dr, d.ffn_norm.as_ptr(), i.x, i.p, D, t, EPS)?;
        let (m, o) = self.ffn(&mut st.side[self.c], &d.up, &d.down, i, FF as i32, t)?;
        k::product(m, o, part, DIM, t, false)?;
        let gate = self.joined(st, &d.moe, step, t)?;
        let (to, from, _) = self.place(false);
        let s = &mut st.side[self.c];
        k::xadd(dr, part, to, from, self.late, marks, s.r.as_ptr(), 0, t, gate.0, gate.1, gate.2)?;
        if let Some((dev, host)) = next {
            if t > 1 {
                k::rms_row(dr, pick, d.out.as_ptr(), s.dh.as_mut_ptr(), D, EPS)?;
            } else {
                k::rms(dr, d.out.as_ptr(), s.dh.as_mut_ptr(), null_mut(), D, 1, EPS)?;
            }
            let (head, extra) = (&en.cards[self.c].head, en.cards[self.c].head.extra());
            head.run(s.dh.as_ptr(), s.head.as_mut_ptr(), s.wide.as_mut_ptr(), s.most.as_mut_ptr(), 0, extra + COMMON, 1, 1, null(), wide)?;
            let (to, from) = self.last();
            k::best(s.head.as_ptr(), (extra + COMMON) as i32, en.cards[self.c].tokens.as_ptr(), head.names(), extra as i32, s.best.as_mut_ptr(), to, from, self.late, dev, if self.c == 0 { host.0 } else { null_mut() }, if self.c == 0 { host.1 } else { null_mut() }, list.map_or(null_mut(), |i| mp(&s.list_h, i)), step.add(1), 1)?;
        }
        Ok(())
    }
    /// Pass `p` of the drafter, over `n` rows.
    unsafe fn pass(mut self, st: &mut State, p: usize, n: usize, next: bool, list: bool) -> R<()> {
        let c = self.c;
        if p == 0 {
            cu::copy_h2d_async(&mut st.side[c].step, &st.ints, 0, INTS).map_err(e)?;
        }
        let ints = st.side[c].step.as_mut_ptr();
        // drafts follow a single given token
        let next = next.then(|| (ints.add(TOKENS + 1 + p), (mp(&st.draft_h, p), mp(&st.prob_h, p))));
        let (tok, h) = if p == 0 { (ints.add(PAIRS), st.side[c].fin.as_ptr()) } else { (if list { mp(&st.ints, TOKENS + p) } else { ints.add(TOKENS + p) }, st.side[c].dh.as_ptr()) };
        self.draft(st, ints.add(3 * (p + 1)), tok, h, n as i32, ints.add(PICK), next, list.then_some(p * 4 * k::RUNS)).map_err(e)
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn body(mut self, st: &mut State, own: usize, best: bool, logits: bool, top: usize, taps: bool, guest: Option<&Part>) -> R<()> {
        let rows = own + guest.map_or(0, |g| g.t as usize);
        let (c, en, t) = (self.c, self.en, rows as i32);
        let cd = &en.cards[c];
        cu::copy_h2d_async(&mut st.side[c].step, &st.ints, 0, INTS).map_err(e)?;
        let ints = st.side[c].step.as_mut_ptr();
        let step = ints as *const i32;
        let own = Part::of(&mut st.side[c], st.cap, self.bound, step, 0, own);
        let parts: Vec<&Part> = std::iter::once(&own).chain(guest).collect();
        let s = &mut st.side[c];
        let h = s.h.as_mut_ptr();
        let (x, wide) = (s.x.as_mut_ptr(), s.wide_x.as_mut_ptr());
        let (i, both) = (self.to(x, wide, false), self.to(x, wide, true));
        k::embed(ints.add(TOKENS), en.emb.as_slice().as_ptr(), h, STREAMS as i32, t).map_err(e)?;
        for n in self.starts(st, 0) {
            k::read(h, n.w, n.norm, n.y, n.p, t, EPS).map_err(e)?;
        }
        let mut layer = 0;
        for (b, bl) in cd.blocks.iter().enumerate() {
            let moe = bl.ffn.as_ref().and_then(|f| f.moe.as_ref());
            if let Some(q) = moe {
                self.experts(st, q, layer, step, t).map_err(e)?;
            }
            let last = self.mixer(st, &bl.mix, b, if matches!(bl.mix, Mix::Dsa { .. }) { both } else { i }, &parts).map_err(e)?;
            let then = bl.ffn.as_ref().map_or_else(|| self.starts(st, b + 1), |f| vec![k::Next { w: f.conn.read.as_ptr(), norm: f.norm.as_ptr(), y: i.x, p: i.p }]);
            self.close(st, last, &bl.conn, null(), NONE, &then, t).map_err(e)?;
            if let Some(f) = &bl.ffn {
                let last = self.ffn(&mut st.side[c], &f.up, &f.down, i, f.inter as i32, t).map_err(e)?;
                let mut gate = NONE;
                if let Some(q) = moe {
                    gate = self.joined(st, q, step, t).map_err(e)?;
                    layer += 1;
                }
                let then = self.starts(st, b + 1);
                let u = if moe.is_some() { st.side[c].r.as_ptr() } else { null() };
                self.close(st, last, &f.conn, u, gate, &then, t).map_err(e)?;
            }
            if taps {
                let s = &mut st.side[c];
                cu::copy_d2h_async(&s.taps_h, b * WIN * STREAMS * DIM, &s.h, rows * STREAMS * DIM).map_err(e)?;
            }
        }
        let s = &mut st.side[c];
        if let Some(g) = guest {
            // its drafter goes on from these
            k::fetch(g.fin, s.fin.as_ptr().add(g.first * DIM), g.t as usize * DIM, cu::cur_stream()).map_err(e)?;
        }
        if best || top > 0 {
            let half = (VOCAB / 2) as i32;
            let exact = if logits { 0 } else { top.max(1) };
            cd.head.run(s.fin.as_ptr(), s.head.as_mut_ptr(), s.wide.as_mut_ptr(), s.most.as_mut_ptr(), cd.head.extra(), VOCAB / 2, t, exact, s.step.as_ptr().add(WITHIN).cast(), s.wide_x.as_mut_ptr()).map_err(e)?;
            if top > 0 {
                k::topk(s.head.as_ptr(), VOCAB / 2, top, rows, s.top_v.as_mut_slice().as_mut_ptr(), s.top_i.as_mut_slice().as_mut_ptr(), s.top_bad.as_mut_ptr(), s.top_ws.as_mut_ptr()).map_err(e)?;
                cu::copy_d2h_async(&s.top_bad_h, 0, &s.top_bad, rows).map_err(e)?;
            }
            if best {
                let (to, from) = self.last();
                k::best(s.head.as_ptr(), half, cd.tokens.as_ptr(), null(), 0, s.best.as_mut_ptr(), to, from, self.late, null_mut(), if c == 0 { mp(&st.best_h, 0) } else { null_mut() }, if c == 0 { mp(&st.sure_h, 0) } else { null_mut() }, null_mut(), null(), t).map_err(e)?;
            }
            if logits {
                cu::copy_d2h_async(&s.head_h, 0, &s.head, rows * VOCAB / 2).map_err(e)?;
            }
        }
        // every place was used an even number of times, so the next window starts with the same marks, whatever its rows
        if self.turn.iter().any(|n| n % 4 != 0) {
            return Err(format!("{:?} exchanges a window", self.turn));
        }
        Ok(())
    }
}
