#!/usr/bin/env python3
"""Paper 35 main run: start one cell with the pilot harness (p35.py, unchanged) after pointing its tokenizer
directory at the model family in use (P35_TOKENIZER_DIR). Same arguments as `p35.py run`.
Why: p35.py names the Qwen3.5-4B tokenizer of the pilot machine. With pre-rendered prompts it is only needed when a
sampled prompt has no stored token ids (runs with --limit); then the pilot path does not exist on the VM
(smoke test, 2026-11-26 17:49 PST).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p35
p35.TOKENIZER_DIR = os.environ["P35_TOKENIZER_DIR"]

# Optional extra llama-server arguments for the main run (P35_SERVER_EXTRA, e.g. "-ub 2048 -b 4096"): throughput
# settings for the 80 GB card, one value for every cell of the main run. They are appended to the command list that
# p35.py builds, so meta.json records them in server_cmd.
_extra = os.environ.get("P35_SERVER_EXTRA", "").split()
if _extra:
    _popen = p35.subprocess.Popen
    def _popen_with_extra(cmd, *a, **k):
        if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("llama-server") and "-m" in cmd:
            cmd += [x for x in _extra]
        return _popen(cmd, *a, **k)
    p35.subprocess.Popen = _popen_with_extra
ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
r = sp.add_parser("run")
r.add_argument("--cell", required=True); r.add_argument("--gguf", required=True); r.add_argument("--lora")
r.add_argument("--blocks", default="S"); r.add_argument("--out", default=p35.PILOT + "/results")
r.add_argument("--parallel", type=int, default=8); r.add_argument("--ctx", type=int, default=4096)
r.add_argument("--port", type=int, default=18135); r.add_argument("--limit", type=int)
r.add_argument("--tag", default="", help="suffix for the output file, e.g. _rerun for the noise-floor repeat")
p35.run(ap.parse_args())
