#!/usr/bin/env python3
"""Token ids of chonk.py's prompts, one line each (`name ids`), for nemo_run."""
import re, sys
from pathlib import Path
src = (Path(__file__).parent / "chonk.py").read_text()
ROOT = Path("/nvme/strata-nemochonk"); M = ROOT / "models"
exec(re.search(r"^sys\.path.*$", src, re.M).group(0).replace("HERE", "Path(__file__).parent"))
import nemochonk_tokenizer as NT
codec = NT.ChatCodec.from_dir(M / "tokenizer-serve")
for name, text in re.findall(r'^    "(\w+)": "(.*)",$', src, re.M):
    print(name, ",".join(map(str, codec.encode(codec.render([{"role": "user", "content": text}], reasoning_effort="low")))))
