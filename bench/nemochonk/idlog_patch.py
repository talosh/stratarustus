# WM_LOG_IDS=FILE: a line per request, "PROMPT id,id,..": the prompt's length, then prompt and reply (tree-q only)
import sys
p=sys.argv[1]+"/crates/strata-wm/src/serve.rs"; s=open(p).read()
a='        self.out.line(&format!("DONE {made} {n} {prompt_ms:.1} {dec_ms:.1} {finish} {accepted} {drafted} {start} 0 0"));\n'
assert s.count(a)==1
s=s.replace(a,'''        if let Ok(p) = std::env::var("WM_LOG_IDS") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                let all: Vec<String> = q.ids.iter().chain(&seq[seq.len() - made..]).map(|t| t.to_string()).collect();
                let _ = writeln!(f, "{n} {}", all.join(","));
            }
        }
'''+a)
open(p,"w").write(s); print("ids are logged")
