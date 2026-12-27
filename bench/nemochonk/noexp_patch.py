# the drafter without its routed experts (NM116a): WM_NEMO_DRAFT_MOE=0
import sys
R=sys.argv[1]+"/crates/wm-engine/src/nemo.rs"
s=open(R).read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(a[:90],s.count(a)); s=s.replace(a,b)
rep("        self.experts(st, &d.moe, en.layers(), step, t)?;\n","        if draft_moe() {\n            self.experts(st, &d.moe, en.layers(), step, t)?;\n        }\n")
rep("        let gate = self.joined(st, &d.moe, step, t)?;\n        let (to, from, _) = self.place(false);\n","        let gate = if draft_moe() { self.joined(st, &d.moe, step, t)? } else { NONE };\n        let (to, from, _) = self.place(false);\n")
rep("k::xadd(dr, part, to, from, self.late, marks, s.r.as_ptr(), 0, t, gate.0, gate.1, gate.2)?;","k::xadd(dr, part, to, from, self.late, marks, if draft_moe() { s.r.as_ptr() } else { null() }, 0, t, gate.0, gate.1, gate.2)?;")
rep("            self.call(st, tier, (p, self.layers()), rows, live)?;\n","            if draft_moe() {\n                self.call(st, tier, (p, self.layers()), rows, live)?;\n            }\n")
rep("let r = r.and_then(|_| if self.fork { join(","let forked = self.fork && (draft_moe() || !matches!(key, Key::Draft { .. }));\n        let r = r.and_then(|_| if forked { join(")
i=s.index("pub struct State {"); i=s.rfind("\n}\n",0,i)+3
s=s[:i]+"""/// WM_NEMO_DRAFT_MOE=0: the drafter without its routed experts (NM116)
fn draft_moe() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_NEMO_DRAFT_MOE").as_deref() != Ok("0"))
}
"""+s[i:]
open(R,"w").write(s); print("drafter's experts can be left out")
