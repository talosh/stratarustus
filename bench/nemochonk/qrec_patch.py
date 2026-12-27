# scratch build (not for the repo): records what the model and the drafter say at every position of a fixed text, the drafter's chain fed with the text itself
R="/nvme/stratarustus-nemo/crates/wm-engine/"
def edit(p,reps):
    s=open(p).read()
    for a,b in reps:
        assert s.count(a)==1,(a[:90],s.count(a)); s=s.replace(a,b)
    open(p,"w").write(s)
edit(R+"src/nemo.rs",[("""pub struct State {
    /// dropped before the buffers they use
""","""pub struct State {
    pub force: Vec<u32>,
    /// per pass: the 64 most likely tokens (logit, token), the log of the sum over all
    pub qrec: Vec<(Vec<(f32, u32)>, f32)>,
    /// dropped before the buffers they use
"""),("""            std::sync::atomic::fence(Acquire);
            st.time[1] += t0.elapsed().as_secs_f64();
            all *= q;
""","""            std::sync::atomic::fence(Acquire);
            st.time[1] += t0.elapsed().as_secs_f64();
            if !st.force.is_empty() {
                if p == 0 { st.qrec.clear() }
                let mut l: Vec<(f32, u32)> = vec![];
                for c in 0..2 {
                    self.on(c)?;
                    cu::stream_synchronize().map_err(e)?;
                    let (x, n) = (self.cards[c].head.extra(), self.cards[c].head.extra() + COMMON);
                    let (mut v, mut names) = (vec![0f32; n], vec![0i32; x.max(1)]);
                    unsafe {
                        cu::copy_wait(v.as_mut_ptr().cast(), st.side[c].head.as_ptr().cast(), 4 * n).map_err(e)?;
                        if x > 0 { cu::copy_wait(names.as_mut_ptr().cast(), self.cards[c].head.names().cast(), 4 * x).map_err(e)?; }
                    }
                    l.extend(v.iter().enumerate().map(|(i, &v)| (v, if i < x { names[i] as u32 } else { (c * COMMON + i - x) as u32 })));
                }
                l.select_nth_unstable_by(64, |a, b| b.0.total_cmp(&a.0));
                let top = l[..64].iter().fold(f32::MIN, |m, v| m.max(v.0));
                let z = l.iter().map(|v| ((v.0 - top) as f64).exp()).sum::<f64>().ln() as f32 + top;
                l.truncate(64);
                l.sort_by(|a, b| b.0.total_cmp(&a.0));
                st.qrec.push((l, z));
                let x = st.force[p] as i32;
                st.draft_h.as_mut_slice()[p] = x;
                for c in 0..2 {
                    self.on(c)?;
                    unsafe { cu::copy_wait(st.side[c].step.as_mut_ptr().add(TOKENS + 1 + p).cast(), (&x as *const i32).cast(), 4).map_err(e)?; }
                }
            }
            all *= q;
""")])
s=open(R+"src/nemo.rs").read()
import re
i=s.index("            graphs: vec![],") if s.count("            graphs: vec![],")==1 else -1
assert i>0,"State's constructor"
s=s[:i]+"            force: vec![],\n            qrec: vec![],\n"+s[i:]
open(R+"src/nemo.rs","w").write(s)
edit(R+"examples/nemo_run.rs",[("""                    let began = Instant::now();
                    let w = en.window(&mut st, &[&ids[at..at + given], &copied].concat(), Ask { drafts: d, best: true, ..Ask::default() })?;
""","""                    if let Ok(f) = std::env::var("WM_QREC") {
                        use std::io::Write;
                        st.force = ids[at + 1..][..5].to_vec();
                        st.cuts = [0.0, 0.0];
                        let w = en.window(&mut st, &ids[at..at + 1], Ask { drafts: 5, best: true, top: 64, logits: false })?;
                        assert!(w.rows == 6 && w.tokens[1..] == ids[at + 1..][..5], "{:?}", w.tokens);
                        st.keep(1);
                        let mut o = vec![ids[at + 1], at as u32, (ids.as_ptr() as usize >> 4) as u32];
                        o.extend(w.top[0][..64].iter().flat_map(|v| [v.0.to_bits(), v.1]));
                        for (l, z) in &st.qrec {
                            o.push(z.to_bits());
                            o.extend(l.iter().flat_map(|v| [v.0.to_bits(), v.1]));
                        }
                        let mut f = std::fs::File::options().create(true).append(true).open(f).unwrap();
                        f.write_all(&o.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                        at += 1;
                        k += 1;
                        continue;
                    }
                    let began = Instant::now();
                    let w = en.window(&mut st, &[&ids[at..at + given], &copied].concat(), Ask { drafts: d, best: true, ..Ask::default() })?;
"""),("""                sample::Cut { temperature: v[0], top_k: v[1] as usize, top_p: v[2], min_p: 0.0 }
""","""                sample::Cut { temperature: v[0], top_k: v[1] as usize, top_p: v[2], min_p: v.get(3).copied().unwrap_or(0.0) }
""")])
print("patched")
