//! RC2-G2: sampled decoding without the full logits download. After the head, each card reduces its vocabulary shard
//! to the exact top-k (value descending, ties by lower index; `cu::topk_rows`) and the host merges the two lists:
//! the same top-k the host scan in serve.rs `dist` finds on the full row. A row holding a NaN comes back whole.
use super::*;

/// Most rows (window rows) and most k per call.
const ROWS: usize = window::WMAX;
pub const TOPK_MAX: usize = 128;

pub struct TopkBuf {
    val: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    flag: DeviceBuffer<i32>,
    ws: DeviceBuffer<i32>,
}

/// One row's selection: its top-k (merged over both cards), or the full logits (the row holds a NaN).
pub enum TopRow {
    Top(Vec<(f32, u32)>),
    Full(Vec<f32>),
}

impl<'a> TpEngine<'a> {
    fn topk_bufs(&self, st: &mut TpState) -> R<()> {
        if st.topk.is_empty() {
            for c in 0..self.nc() {
                cu::set_device(self.devs[c]).map_err(e)?;
                st.topk.push(TopkBuf {
                    val: DeviceBuffer::new(ROWS * TOPK_MAX).map_err(e)?,
                    idx: DeviceBuffer::new(ROWS * TOPK_MAX).map_err(e)?,
                    flag: DeviceBuffer::new(ROWS).map_err(e)?,
                    ws: DeviceBuffer::new(cu::topk_ws_len(ROWS)).map_err(e)?,
                });
            }
        }
        Ok(())
    }

    /// The device work producing `rows` rows of logits has completed (both cards synchronised). `win`: the window
    /// scratch holds them, else the single-token scratch.
    fn topk_collect(&self, st: &mut TpState, rows: usize, k: usize, win: bool) -> R<Vec<TopRow>> {
        assert!((1..=ROWS).contains(&rows) && (1..=TOPK_MAX).contains(&k));
        self.topk_bufs(st)?;
        let ns: Vec<usize> = self.head.iter().map(|h| h.rows()).collect();
        for c in 0..self.nc() {
            cu::set_device(self.devs[c]).map_err(e)?;
            let lg = if win { st.win.as_ref().unwrap().sc[c].logits.as_ref().unwrap() } else { st.sc[c].logits.as_ref().unwrap() };
            let b = &mut st.topk[c];
            cu::topk_rows(lg, ns[c], k, rows, &mut b.val, &mut b.idx, &mut b.flag, &mut b.ws).map_err(e)?;
        }
        let mut got = vec![];
        for c in 0..self.nc() {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
            let b = &st.topk[c];
            got.push((b.val.slice(0, rows * k).to_vec().map_err(e)?, b.idx.slice(0, rows * k).to_vec().map_err(e)?, b.flag.slice(0, rows).to_vec().map_err(e)?));
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            if got.iter().any(|g| g.2[r] != 0) {
                let mut full = Vec::with_capacity(ns.iter().sum());
                for c in 0..self.nc() {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    let lg = if win { st.win.as_ref().unwrap().sc[c].logits.as_ref().unwrap() } else { st.sc[c].logits.as_ref().unwrap() };
                    full.extend(lg.slice(r * ns[c], ns[c]).to_vec().map_err(e)?);
                }
                out.push(TopRow::Full(full));
                continue;
            }
            let kk: Vec<usize> = ns.iter().map(|&n| k.min(n)).collect();
            let sh: Vec<(&[f32], &[i32], usize)> = (0..self.nc()).map(|c| (&got[c].0[r * k..r * k + kk[c]], &got[c].1[r * k..r * k + kk[c]], if c == 0 { 0 } else { ns[0] })).collect();
            out.push(TopRow::Top(cu::topk_merge(&sh, k)));
        }
        Ok(out)
    }

    /// Row `r` of the last head's logits (the window's when `win`), full: the host path for a row the top-k cannot
    /// serve. Valid until the next forward.
    pub fn logits_row(&self, st: &mut TpState, win: bool, r: usize) -> R<Vec<f32>> {
        let mut full = vec![];
        for c in 0..self.nc() {
            cu::set_device(self.devs[c]).map_err(e)?;
            let n = self.head[c].rows();
            let lg = if win { st.win.as_ref().unwrap().sc[c].logits.as_ref().unwrap() } else { st.sc[c].logits.as_ref().unwrap() };
            full.extend(lg.slice(r * n, n).to_vec().map_err(e)?);
        }
        Ok(full)
    }

    /// `forward` returning the next-token top-k instead of the logits.
    pub fn forward_topk(&self, st: &mut TpState, token: u32, k: usize) -> R<TopRow> {
        let t_enq = std::time::Instant::now();
        self.launch(st, token, true)?;
        st.enqueue_us = t_enq.elapsed().as_secs_f64() * 1e6;
        for c in 0..self.nc() {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
        }
        let r = self.topk_collect(st, 1, k, false)?;
        st.pos += 1;
        Ok(r.into_iter().next().unwrap())
    }

    /// `forward_window_pending` returning each row's top-k instead of its logits; follow with `window_accept`.
    pub fn forward_window_topk(&self, st: &mut TpState, tokens: &[u32], k: usize) -> R<Vec<TopRow>> {
        let t = tokens.len();
        self.win_state(st)?;
        self.prepare_window(st, tokens)?;
        self.run_window_body(st, t, true)?;
        for c in 0..self.nc() {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
        }
        self.topk_collect(st, t, k, true)
    }
}
