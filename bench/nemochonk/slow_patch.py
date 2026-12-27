# temporary, for nemo.rs: prints every window that takes longer than WM_SLOW ms (60) with its calls; WM_BALLAST_LATE=1: windows do not wait for the ballast. The caller restores the file.
def rep(s,a,b,n=1):
    assert s.count(a)==n,(a[:110],s.count(a)); return s.replace(a,b)
p="/nvme/stratarustus-nemo/crates/wm-engine/src/nemo.rs"; s=open(p).read()
s=rep(s,"        w.iter().flatten().for_each(|w| w.settle());\n","        if std::env::var(\"WM_BALLAST_LATE\").is_err() {\n            w.iter().flatten().for_each(|w| w.settle());\n        }\n")
s=rep(s,"        st.time[2] += t1.elapsed().as_secs_f64();\n","        st.time[2] += t1.elapsed().as_secs_f64();\n        DIAG.with(|d| d.borrow_mut().push((i, (t1 - t0).as_secs_f32() * 1e3, t1.elapsed().as_secs_f32() * 1e3)));\n")
s=rep(s,"        let weights = self.weigh(100)?;\n","        let weights = self.weigh(100)?;\n        DIAG.with(|d| d.borrow_mut().clear());\n        let (held, long, had) = (t1.elapsed(), std::env::var(\"WM_SLOW\").ok().and_then(|v| v.parse().ok()).unwrap_or(60.0), given.len());\n        let caps = st.time[5];\n")
s=rep(s,"        st.time[4] += (t1 - t0).as_secs_f64();\n","""        st.time[4] += (t1 - t0).as_secs_f64();
        let all = t0.elapsed().as_secs_f64() * 1e3;
        if all > long {
            let calls = DIAG.with(|d| d.borrow().iter().filter(|c| c.1 > 5.0 || c.2 > 5.0).map(|c| format!("{}: {:.1} + {:.1}", c.0, c.1, c.2)).collect::<Vec<_>>());
            eprintln!("[nemo] SLOW window {} at {} with {had} given, {} drafts ({passes} passes), pairs {pairs}: {all:.1} ms; before {:.1}, ballast {:.2}, captures {:.1}, until the last call {:.1}, end {:.1}; calls over 5 ms (routing + experts) {calls:?}",
                st.seq, st.pos, tokens.len() - had, (t1 - t0).as_secs_f64() * 1e3, held.as_secs_f64() * 1e3, (st.time[5] - caps) * 1e3, (t3 - t1).as_secs_f64() * 1e3, t3.elapsed().as_secs_f64() * 1e3);
        }
""")
i=s.index("\nimpl<'a> Pass<'a> {")
s=s[:i]+"\nthread_local! { static DIAG: std::cell::RefCell<Vec<(usize, f32, f32)>> = const { std::cell::RefCell::new(vec![]) }; }\n"+s[i:]
open(p,"w").write(s)
