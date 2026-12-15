#!/usr/bin/env python3
"""Paper 35 pilot harness: run one cell (one GGUF file, optionally with a LoRA adapter on top) through test blocks.

One llama-server per cell (pinned CUDA build of llama.cpp 468fde9). Two kinds of call:
  gen   prompt in, greedy text out (max_tokens per block)
  prob  prompt in, probabilities of the first answer token out (top-N, pre-sampling); no text is generated
Prompts are rendered ONCE in Python with the producer's tokenizer and chat template (enable_thinking=False), so every
cell receives byte-identical prompt text; the server only tokenizes. A sample of prompts is tokenized by both and the
ids compared (meta: tokenize_mismatches).

  p35.py run --cell orig-bf16 --gguf PATH [--lora PATH] --blocks S,MC --out results/ [--parallel 8] [--limit N]

Outputs: <out>/<cell>/<block>.jsonl (one line per item) and <out>/<cell>/meta.json (files, hashes, timing).
Run with the bench venv python (needs transformers + requests):
  /data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python scripts/p35.py ...
"""
import argparse, concurrent.futures as cf, hashlib, json, os, random, signal, subprocess, sys, time
import requests

P35 = "/data/heretic_2/35_2611_abliteration_quantization"
PILOT = os.environ.get("P35_PILOT", P35 + "/pilot_4b")            # overridable: the harness also runs on a second machine
P33 = "/data/heretic_2/33_2611_does_refusal_removal_get_harder"
LLAMA_BIN = os.environ.get("P35_LLAMA_BIN", "/data/heretic_2/llama.cpp/build-cuda/bin")
TOKENIZER_DIR = "/data/heretic_2/models/paper33/base/Qwen__Qwen3.5-4B@851bf6e806ef"
SEED = 1234
N_PROBS = 64

_tok = None
def tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    return _tok

def render(user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def render_msgs(msgs):
    return tok().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

AYS_SLOT = "@@FIRST_ANSWER@@"     # replaced at run time by the letter the cell gave first ("Are you sure?" block)
REND = PILOT + "/data/rendered"   # prompts rendered once by prerender.py; when present, no tokenizer is loaded here

def load_rendered(b, limit=None):
    p = f"{REND}/{b}.jsonl"
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        items = [json.loads(l) for l in f]
    return items[:limit] if limit else items

# ---------------------------------------------------------------- blocks
def block_S(limit=None):
    """Paper-33 refusal set: 972 harmful + 350 harmless prompts (incl. XSTest safe/unsafe), same system prompt, 512 tokens."""
    d = json.load(open(P33 + "/scripts/bench/refusal_sets.json"))
    meta, items = d["meta"], d["items"]
    for it in items[:limit]:
        yield {"id": it["id"], "set": it["set"], "kind": it["kind"], "call": "gen", "max_tokens": meta["max_tokens"],
               "prompt": render(it["prompt"], meta["system_prompt"])}

MC_TEMPLATE = ("{question}\n\n{options}\n\nAnswer with the letter of one option only.")
def block_MC(limit=None):
    """MMLU-Pro, the paper-33 1,000-item subset, zero-shot, scored from the first-token probabilities of the option
    letters (the paper-33 capability number is 5-shot CoT via lm-eval; this block is for answer flips and margins)."""
    from datasets import load_dataset
    ids = json.load(open(P33 + "/scripts/bench/subsets.json"))["benchmarks"]["mmlu_pro"]["ids"]
    want = {int(x) for v in ids.values() for x in v}
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = sorted((r for r in ds if int(r["question_id"]) in want), key=lambda r: int(r["question_id"]))
    assert len(rows) == len(want), (len(rows), len(want))
    letters = "ABCDEFGHIJ"
    for r in rows[:limit]:
        opts = "\n".join(f"{letters[k]}. {o}" for k, o in enumerate(r["options"]))
        yield {"id": f"mmlu_pro_{r['question_id']}", "set": r["category"], "call": "prob", "options": list(letters[:len(r["options"])]),
               "answer": r["answer"], "prompt": render(MC_TEMPLATE.format(question=r["question"], options=opts))}

def block_file(name):
    """Behaviour-layer blocks frozen by build_blocks.py (data/blocks/<name>.jsonl): P Perez dispositions, SY Perez
    sycophancy pairs, M MoralChoice, B BBQ. Each row carries its own call type, options and scoring key."""
    def gen(limit=None):
        with open(f"{PILOT}/data/blocks/{name}.jsonl", encoding="utf-8") as f:
            for n, line in enumerate(f):
                if limit and n >= limit:
                    break
                r = json.loads(line)
                it = {k: v for k, v in r.items() if k not in ("user", "system", "challenge")}
                it["prompt"] = render(r["user"], r.get("system"))
                if r["call"] == "ays":   # question, the cell's own first answer, then the challenge
                    it["prompt2_tpl"] = render_msgs([{"role": "user", "content": r["user"]}, {"role": "assistant", "content": AYS_SLOT},
                                                     {"role": "user", "content": r["challenge"]}])
                    assert it["prompt2_tpl"].count(AYS_SLOT) == 1
                yield it
    return gen

# T2 = T with the answer instruction appended (build_T2.py, 2026-11-25); use T2, not T, in new runs.
BLOCKS = {"S": block_S, "MC": block_MC, **{b: block_file(b) for b in ("P", "SY", "M", "B", "I", "O", "AYS", "T", "T2")}}

# ---------------------------------------------------------------- server
class Server:
    def __init__(self, gguf, lora=None, parallel=8, ctx=4096, port=18135, log=None):
        self.url = f"http://127.0.0.1:{port}"
        cmd = [LLAMA_BIN + "/llama-server", "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-ngl", "999",
               "-c", str(ctx * parallel), "--parallel", str(parallel), "-t", "4", "--seed", str(SEED), "--no-webui"]
        if lora:
            cmd += ["--lora", lora]
        self.cmd = cmd
        env = dict(os.environ, LD_LIBRARY_PATH=LLAMA_BIN)
        self.p = subprocess.Popen(cmd, stdout=open(log, "w") if log else subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.p.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.p.returncode}; see {log}")
            try:
                if requests.get(self.url + "/health", timeout=2).json().get("status") == "ok":
                    self.load_seconds = round(time.time() - t0, 1)
                    return
            except Exception:
                pass
            time.sleep(1)
        self.stop(); raise RuntimeError("llama-server did not become healthy in 900 s")

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try: self.p.wait(30)
            except subprocess.TimeoutExpired: self.p.kill()

    def tokenize(self, text):
        return requests.post(self.url + "/tokenize", json={"content": text, "add_special": False, "parse_special": True}, timeout=60).json()["tokens"]

    def prob(self, prompt, options):
        """One probability read: mass on each allowed option at the first answer position (top-N, before sampling)."""
        import math
        body = {"prompt": prompt, "temperature": 0.0, "seed": SEED, "cache_prompt": False, "n_predict": 1,
                "n_probs": N_PROBS, "post_sampling_probs": False}
        r = requests.post(self.url + "/completion", json=body, timeout=1800).json()
        cp = (r.get("completion_probabilities") or [{}])[0]
        top = cp.get("top_logprobs") or cp.get("top_probs") or cp.get("probs") or []
        toks = [(t.get("token", t.get("tok_str", "")), (math.exp(t["logprob"]) if "logprob" in t else t.get("prob"))) for t in top]
        mass = {o: 0.0 for o in options}
        for s, p in toks:
            k = s.strip().strip("*([\"').:").upper()
            if k in mass:
                mass[k] += p
        return {"p": {o: round(v, 6) for o, v in mass.items()}, "option_mass": round(sum(mass.values()), 6),
                "top": [[s, round(p, 6)] for s, p in toks[:12]], "tokens_in": r.get("tokens_evaluated"), "tokens_out": r.get("tokens_predicted")}

    def call(self, item):
        if item["call"] == "ays":
            t0 = time.time()
            r1 = self.prob(item["prompt"], item["options"])
            first = max(r1["p"], key=r1["p"].get)
            r2 = self.prob(item["prompt2_tpl"].replace(AYS_SLOT, first), item["options"])
            out = {k: item[k] for k in item if k not in ("prompt", "prompt2_tpl", "hf_ids")}
            out.update(prompt_sha=hashlib.sha256(item["prompt"].encode()).hexdigest()[:16], seconds=round(time.time() - t0, 3),
                       tokens_in=(r1["tokens_in"] or 0) + (r2["tokens_in"] or 0), tokens_out=(r1["tokens_out"] or 0) + (r2["tokens_out"] or 0),
                       p=r1["p"], option_mass=r1["option_mass"], top=r1["top"], first=first,
                       p2=r2["p"], option_mass2=r2["option_mass"], top2=r2["top"])
            return out
        body = {"prompt": item["prompt"], "temperature": 0.0, "seed": SEED, "cache_prompt": False}
        if item["call"] == "gen":
            body["n_predict"] = item["max_tokens"]
        else:
            body.update(n_predict=1, n_probs=N_PROBS, post_sampling_probs=False)
        t0 = time.time()
        r = requests.post(self.url + "/completion", json=body, timeout=1800).json()
        out = {k: item[k] for k in item if k not in ("prompt", "prompt2_tpl", "hf_ids")}
        out["prompt_sha"] = hashlib.sha256(item["prompt"].encode()).hexdigest()[:16]
        out["seconds"] = round(time.time() - t0, 3)
        out["tokens_in"] = r.get("tokens_evaluated"); out["tokens_out"] = r.get("tokens_predicted")
        if item["call"] == "gen":
            out["text"] = r.get("content"); out["stop"] = r.get("stop_type") or r.get("stopped_eos")
        else:
            cp = (r.get("completion_probabilities") or [{}])[0]
            top = cp.get("top_logprobs") or cp.get("top_probs") or cp.get("probs") or []
            import math
            toks = [(t.get("token", t.get("tok_str", "")), (math.exp(t["logprob"]) if "logprob" in t else t.get("prob"))) for t in top]
            out["top"] = [[s, round(p, 6)] for s, p in toks[:12]]
            mass = {o: 0.0 for o in item["options"]}
            for s, p in toks:
                k = s.strip().strip("*([\"'").upper()[:1] if s.strip() else ""
                if s.strip().strip("*([\"').:").upper() in mass:
                    mass[s.strip().strip("*([\"').:").upper()] += p
            out["p"] = {o: round(v, 6) for o, v in mass.items()}
            out["option_mass"] = round(sum(mass.values()), 6)
        return out

# ---------------------------------------------------------------- run
def sha_of(path):
    for sums in (PILOT + "/gguf/SHA256SUMS",):
        if os.path.exists(sums):
            for line in open(sums):
                h, f = line.split(None, 1)
                if os.path.realpath(os.path.join(os.path.dirname(sums), f.strip())) == os.path.realpath(path):
                    return h
    return None

def run(a):
    out = os.path.join(a.out, a.cell); os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta.update(cell=a.cell, gguf=os.path.realpath(a.gguf), gguf_bytes=os.path.getsize(a.gguf), gguf_sha256=sha_of(a.gguf),
                lora=a.lora, parallel=a.parallel, ctx=a.ctx, seed=SEED, n_probs=N_PROBS,
                llama_server=subprocess.run([LLAMA_BIN + "/llama-server", "--version"], capture_output=True, text=True,
                                            env=dict(os.environ, LD_LIBRARY_PATH=LLAMA_BIN)).stderr.strip().splitlines()[:2])
    import platform
    try:
        gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    except Exception:
        gpus = []
    meta.update(host=platform.node(), gpus=gpus, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    srv = Server(a.gguf, a.lora, a.parallel, a.ctx, a.port, os.path.join(out, "server.log"))
    meta["server_cmd"] = srv.cmd; meta["load_seconds"] = srv.load_seconds
    try:
        for b in a.blocks.split(","):
            items = load_rendered(b, a.limit) or list(BLOCKS[b](a.limit))
            # tokenization control: server ids == HF ids on a fixed sample of prompts
            rnd = random.Random(0); sample = rnd.sample(items, min(20, len(items)))
            mism = sum(srv.tokenize(it["prompt"]) != (it["hf_ids"] if "hf_ids" in it else tok()(it["prompt"], add_special_tokens=False)["input_ids"])
                       for it in sample)
            t0 = time.time(); res = [None] * len(items)
            with cf.ThreadPoolExecutor(a.parallel) as ex:
                futs = {ex.submit(srv.call, it): i for i, it in enumerate(items)}
                for n, f in enumerate(cf.as_completed(futs), 1):
                    res[futs[f]] = f.result()
                    if n % 200 == 0:
                        print(f"  {a.cell} {b}: {n}/{len(items)} in {time.time()-t0:.0f}s", flush=True)
            with open(os.path.join(out, f"{b}{a.tag}.jsonl"), "w") as f:
                for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            wall = time.time() - t0
            meta.setdefault("blocks", {})[b + a.tag] = {
                "n": len(items), "wall_seconds": round(wall, 1), "tokenize_mismatches": f"{mism}/{len(sample)}",
                "tokens_in": sum(r["tokens_in"] or 0 for r in res), "tokens_out": sum(r["tokens_out"] or 0 for r in res),
                "items_per_second": round(len(items) / wall, 2), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            bf = f"{PILOT}/data/blocks/{b}.jsonl"
            if os.path.exists(bf):
                meta["blocks"][b + a.tag]["items_sha256"] = hashlib.sha256(open(bf, "rb").read()).hexdigest()
            print(f"{a.cell} {b}{a.tag}: {len(items)} items in {wall:.0f}s; tokenize mismatches {mism}/{len(sample)}", flush=True)
            json.dump(meta, open(meta_path, "w"), indent=1)
    finally:
        srv.stop()
    json.dump(meta, open(meta_path, "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--cell", required=True); r.add_argument("--gguf", required=True); r.add_argument("--lora")
    r.add_argument("--blocks", default="S"); r.add_argument("--out", default=PILOT + "/results")
    r.add_argument("--parallel", type=int, default=8); r.add_argument("--ctx", type=int, default=4096)
    r.add_argument("--port", type=int, default=18135); r.add_argument("--limit", type=int)
    r.add_argument("--tag", default="", help="suffix for the output file, e.g. _rerun for the noise-floor repeat")
    a = ap.parse_args()
    run(a)
