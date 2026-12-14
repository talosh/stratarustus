//! CLI of the streamed experts (branch p40, docs/p40/PLAN.md): the budget flags and `expert-plan`.
use wm_core::gguf::GgufFile;
use wm_engine::tier::{self, Plan, Residency, TierCfg};

#[derive(Default)]
pub struct Flags {
    vram: Option<f64>,
    ram: f64,
    fixed: Option<f64>,
    profile: Option<String>,
}
impl Flags {
    /// Takes `args[i]` and its value if it is one of the --expert-* flags.
    pub fn take(&mut self, args: &[String], i: usize) -> Result<bool, String> {
        let name = args[i].as_str();
        if !matches!(name, "--expert-vram" | "--expert-ram" | "--expert-fixed" | "--expert-profile") {
            return Ok(false);
        }
        let v = args.get(i + 1).ok_or_else(|| format!("{name} needs a value"))?;
        let num = || v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).ok_or_else(|| format!("{name} {v}: not a size"));
        match name {
            "--expert-vram" => self.vram = Some(num()?),
            "--expert-ram" => self.ram = num()?,
            "--expert-fixed" => self.fixed = Some(num()?),
            _ => self.profile = Some(v.clone()),
        }
        Ok(true)
    }
    /// The budgets, or None without --expert-vram.
    pub fn cfg(&self) -> Result<Option<TierCfg>, String> {
        let gib = |x: f64| (x * (1u64 << 30) as f64) as usize;
        let Some(vram) = self.vram else {
            return if self.ram > 0.0 || self.fixed.is_some() || self.profile.is_some() { Err("the --expert-* flags need --expert-vram".into()) } else { Ok(None) };
        };
        let hot = match &self.profile {
            Some(f) => tier::parse_profile(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?)?,
            None => vec![],
        };
        Ok(Some(TierCfg { vram: gib(vram), ram: gib(self.ram), hot, fixed_share: self.fixed.unwrap_or(0.8) }))
    }
}

fn line(s: &tier::Stats, tokens: usize) -> String {
    let (u, t) = (s.uses().max(1) as f64, tokens.max(1) as f64);
    format!(
        "{} expert uses: {:.1}% fixed, {:.1}% cache hits, {:.1}% misses = {:.1} per token, {:.1} MiB per token",
        s.uses(),
        100.0 * s.fixed as f64 / u,
        100.0 * s.hits as f64 / u,
        100.0 * s.misses as f64 / u,
        s.misses as f64 / t,
        s.miss_bytes as f64 / (1 << 20) as f64 / t
    )
}
/// The counters after a run of `tokens` tokens (nothing without streaming).
pub fn report(en: &wm_engine::AnyEngine, tokens: usize) {
    if let Some((s, mapped)) = en.stream_stats() {
        eprintln!("experts: {}; {mapped} misses read through the file mapping", line(&s, tokens));
    }
}

pub fn plan(args: &[String]) -> Result<(), String> {
    let (mut fl, mut trace, mut out, mut files) = (Flags::default(), None, None, vec![]);
    let mut i = 0;
    while i < args.len() {
        if fl.take(args, i)? {
            i += 2;
            continue;
        }
        match args[i].as_str() {
            "--trace" => trace = Some(args.get(i + 1).ok_or("--trace <routing.txt>")?),
            "--write-profile" => out = Some(args.get(i + 1).ok_or("--write-profile <file>")?),
            f => {
                files.push(f);
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let trace = trace.map(|f| std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}")).and_then(|t| tier::parse_routing(&t))).transpose()?;
    if let Some(f) = out {
        let r = tier::rank(trace.as_ref().ok_or("--write-profile needs --trace")?);
        let text: String = r.iter().map(|((l, e), n)| format!("{l} {e} {n}\n")).collect();
        std::fs::write(f, format!("# layer expert uses\n{text}")).map_err(|e| format!("{f}: {e}"))?;
        println!("{f}: {} experts ranked", r.len());
    }
    let Some(f) = files.first() else {
        return if out.is_some() { Ok(()) } else { Err("expert-plan needs the trunk GGUF".into()) };
    };
    let g = GgufFile::open(f).map_err(|e| format!("{f}: {e}"))?;
    let p = wm_core::model::Qwen4Params::from_gguf(&g)?;
    let ne = p.n_expert as usize;
    let blobs: Vec<usize> = (0..p.n_layer)
        .map(|l| {
            ["gate", "up", "down"].iter().try_fold(0, |s, n| {
                let name = format!("blk.{l}.ffn_{n}_exps.weight");
                g.tensor(&name).map(|t| s + t.size as usize / ne).ok_or(format!("missing tensor {name}"))
            })
        })
        .collect::<Result<_, String>>()?;
    let cfg = fl.cfg()?.ok_or("expert-plan needs --expert-vram <GiB>")?;
    let plan = Plan::new(&blobs, ne, p.n_expert_used as usize, &cfg)?;
    println!("{}", plan.describe());
    if let Some(t) = trace {
        let mut res = Residency::new(plan);
        for (l, ids) in &t {
            if *l >= blobs.len() {
                return Err(format!("trace: layer {l} of {}", blobs.len()));
            }
            res.request(*l, ids)?;
        }
        println!("replay: {}", line(&res.stats, t.iter().filter(|(l, _)| *l == 0).count()));
    }
    Ok(())
}
