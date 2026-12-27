# simulation of fewer bits in the main matrices (tree-q only): WM_NEMO_FAKE="all:7,ffn:6", WM_NEMO_ALT=DIR (weights rounded elsewhere), WM_NEMO_FAKE_LOG=FILE
import sys
R=sys.argv[1]+"/crates/"
def edit(p,reps):
    s=open(p).read()
    for a,b in reps:
        assert s.count(a)==1,(a[:90],s.count(a)); s=s.replace(a,b)
    open(p,"w").write(s)
q=open(sys.argv[2]).read()
i=q.index("thread_local! {\n    /// simulation: which matrix"); j=q.index("pub fn pack8",i)
# what stands between the helpers and pack8 (its own comment) stays the tree's
helpers=q[i:j]; k=helpers.rfind("\n/// "); 
helpers=helpers[:helpers.index("    Some(b.chunks_exact(4)")]+"    Some(b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())\n}\n"
p=R+"wm-cuda/src/nemo.rs"; s=open(p).read()
a=s.index("pub fn pack8"); c=s.rfind("\n}\n",0,a)+3
s=s[:c]+helpers+s[c:]
open(p,"w").write(s)
b=q.index("pub fn pack8"); body=q[b:q.index("{",b)+1]
s=open(p).read(); a=s.index("pub fn pack8"); head=s[a:s.index("\n",a)+1]
edit(p,[(head,head+"""    let lim = ((1u32 << (fake() - 1)) - 1) as f32;
    let other = alt(w.len());
    if let Ok(v) = std::env::var("WM_NEMO_FAKE_LOG") {
        use std::io::Write;
        let _ = std::fs::OpenOptions::new().create(true).append(true).open(v).and_then(|mut f| writeln!(f, "{:?} k {k} rows {} lim {lim} other {}", NAME.with(|n| n.borrow().clone()), w.len() / k, other.is_some()));
    }
    let lim = if other.is_some() { 127.0 } else { lim };
    let w: Vec<f32> = other.unwrap_or_else(|| w.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect());
    let w = &w[..];
"""),
("    let top = w.iter().map(|h| h & 0x7fff).max().unwrap_or(0);\n","    let top = w.iter().fold(0f32, |m, v| m.max(v.abs()));\n"),
("    let base = ((f32::from_bits((top as u32) << 16) / 127.0).to_bits() >> 23).saturating_sub(30).max(1) << 23;\n","    let base = ((top / lim).to_bits() >> 23).saturating_sub(30).max(1) << 23;\n"),
("std::array::from_fn(|i| f32::from_bits((x[i] as u32) << 16));","std::array::from_fn(|i| x[i]);"),
("let most = ((top / 127.0).to_bits()","let most = ((top / lim).to_bits()"),
("let q = x.map(|v| ((v / s).clamp(-127.0, 127.0) + 12582912.0) - 12582912.0);","let q = x.map(|v| ((v / s).clamp(-lim, lim) + 12582912.0) - 12582912.0);")])
e=open(sys.argv[3]).read()
for l in ("k::NAME.with(|v| v.borrow_mut().0 = n.to_string());","k::NAME.with(|v| v.borrow_mut().1 = c);"): assert e.count(l)==1
p=R+"wm-engine/src/nemo.rs"; s=open(p).read()
el=e.split("\n"); sl=s.split("\n")
for l in ("k::NAME.with(|v| v.borrow_mut().0 = n.to_string());","k::NAME.with(|v| v.borrow_mut().1 = c);"):
    at=[n for n,x in enumerate(el) if l in x][0]
    before=el[at-1]; assert sl.count(before)>=1,before
    c=[n for n,x in enumerate(sl) if x==before and (sl[n+1]==el[at+1])]; assert len(c)==1,(before,len(c))
    sl.insert(c[0]+1,el[at])
open(p,"w").write("\n".join(sl))
print("fake bits in")
