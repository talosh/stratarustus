# a build of nemo_run that writes recorded texts with sampled windows: WM_NEMO_FORCE=REC (records of WM_QREC) with --after; WM_NEMO_SAMPLE as for replies; WM_DRAW_T: q^(1/t); WM_DRAW_CUTS=a:b:c
p="/nvme/stratarustus-nemo/crates/wm-engine/examples/nemo_run.rs"; s=open(p).read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(a[:90],s.count(a)); s=s.replace(a,b)
rep("""                    let w = en.window(&mut st, &[&ids[at..at + given], &copied].concat(), Ask { drafts: d, best: true, ..Ask::default() })?;
""","""                    let toks_in = [&ids[at..at + given], &copied].concat();
                    let w = match &force {
                        None => en.window(&mut st, &toks_in, Ask { drafts: d, best: true, ..Ask::default() })?,
                        Some(rec) => {
                            let draws = std::env::var("WM_NEMO_SAMPLE").is_ok_and(|v| v.ends_with(":d"));
                            let tau: f32 = std::env::var("WM_DRAW_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
                            let cuts: Vec<f32> = std::env::var("WM_DRAW_CUTS").unwrap_or("0.2:0.5:0.8".into()).split(':').map(|v| v.parse().unwrap()).collect();
                            let c = sample::Cut { temperature: 1.0, top_k: 64, top_p: 1.0, min_p: 0.005 };
                            let (mut i, mut sure) = (0usize, 1.0f32);
                            let mut choose = |top: &[(f32, u32)], best: f32| -> (Option<u32>, bool) {
                                sure *= best;
                                if !(sure >= cuts[(i > 0) as usize]) { return (None, false) }
                                let q = sample::dist(top, &sample::Cut { temperature: tau, ..c });
                                let Some(p) = rec.get(&(text, at + i)) else { return (None, false) };
                                let x = ids[at + i + 1];
                                let share = |d: &[(u32, f64)], t: u32| d.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1);
                                // the text's token as often as a draw from q would have been kept as it
                                let t = if frng.uniform() * share(p, x).max(1e-9) < share(&q, x) { x } else { sample::draw_rest(&q, p, &mut frng) };
                                let most = q.iter().fold(0.0f64, |m, x| m.max(x.1));
                                sure *= (share(&q, t) / most) as f32;
                                i += 1;
                                (Some(t), sure >= cuts[2])
                            };
                            en.window_by(&mut st, &toks_in, Ask { drafts: d, best: false, logits: false, top: 64, within: if std::env::var("WM_NEAR").as_deref() != Ok("0") { 200f32.ln() + 1e-3 } else { 0.0 } }, if draws && d > 0 { Some(&mut choose) } else { None })?
                        }
                    };
""")
rep("""                    if k >= 8 {
                        (wins, toks) = (wins + 1, toks + keep);
                        right += (0..keep).filter(|&i| w.best[i] == ids[at + i + 1]).count();
""","""                    if k >= 8 {
                        (wins, toks) = (wins + 1, toks + keep);
                        right += w.rows;
""")
rep("""            for (ids, &from) in prompts.iter().zip(&after) {
                let mut st = en.new_state(ctx)?;
""","""            let mut frng = sample::Rng(1000 + r as u64);
            for (text, (ids, &from)) in prompts.iter().zip(&after).enumerate() {
                let mut st = en.new_state(ctx)?;
""")
rep("""    if !after.is_empty() {
        en.limit(""","""    let force: Option<std::collections::HashMap<(usize, usize), Vec<(u32, f64)>>> = std::env::var("WM_NEMO_FORCE").ok().map(|f| {
        let b = std::fs::read(&f).unwrap();
        let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let (mut m, mut text, mut last) = (std::collections::HashMap::new(), 0usize, None);
        let c = sample::Cut { temperature: 1.0, top_k: 64, top_p: 1.0, min_p: 0.005 };
        let mut bad = 0;
        for r in v.chunks_exact(3 + 128 + 5 * 129) {
            if last.is_some_and(|l: u32| r[1] != l + 1) { text += 1 }
            last = Some(r[1]);
            bad += (prompts[text].get(r[1] as usize + 1) != Some(&r[0])) as usize;
            let top: Vec<(f32, u32)> = r[3..131].chunks_exact(2).map(|c| (f32::from_bits(c[0]), c[1])).collect();
            m.insert((text, r[1] as usize), sample::dist(&top, &c));
        }
        println!("{} positions of {} texts recorded, {bad} do not fit", m.len(), text + 1);
        m
    });
    if !after.is_empty() {
        en.limit(""")
s=s.replace("{:.1} % as the text;","{:.1} % (rows a hundred tokens);")
open(p,"w").write(s)
