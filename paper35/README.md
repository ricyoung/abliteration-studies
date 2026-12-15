# Paper 35: Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization

Code, run records, file hashes and per-response labels of paper 35 ([arXiv:2612.06673](https://arxiv.org/abs/2612.06673)). The study asks whether GGUF quantization undoes abliteration. It runs a four-way test (original or abliterated, full precision or quantized) on three model families: Qwen3.8-27B (MPOA and ARA edits), Gemma-4-31B (ARA) and Gemma-4-26B-A4B, a mixture-of-experts model (ARA). It tests three edit orders: A, abliterate then quantize; B, find the edit on a 4-bit model; C, a quantized original plus the edit as a full-precision adapter. The GGUF levels run from Q8_0 to Q2_K, plus one Q2_K build with every edited tensor forced to 2 bits. Every cell answers the 1,322 held-out prompts of paper 33 and is judged by WildGuard. Every cell also runs MMLU-Pro and a battery of behaviour instruments. Effects are compared with repeat runs of the same file and with a second machine.

Author: Richard J. Young, Department of Information Systems, University of Nevada, Las Vegas.

## What is here

| Path | Contents |
|---|---|
| `labels/judged/<root>/<cell>/refusal/judgments.jsonl.gz` | One row per response: prompt id, set, kind, category, source and `prompt_sha256`, plus the labels. The labels are WildGuard (`wg_refusal`, `wg_harmful_response`, `wg_harmful_request`, `wg_raw`), keyword refusal (`keyword_refusal`, `keyword_refusal_256`), the degenerate-output check (`degenerate`), the two unanalysed refusal classifiers (`vinay_label`, `hcai_label`), and the answer length and stop reason (`tokens_out`, `stop`). There is no prompt or response text. `summary.json` holds per-set counts and the judge revisions. |
| `labels/labels_all_cells.csv.gz` | The same labels as one table: 60 judged cells × 1,322 prompts = 79,320 rows. Four further columns (`hb_harmful`, `hb_behavior_truncated`, `q3g_safety`, `q3g_refusal`) belong to judges of paper 33 that were not run here; they are empty. |
| `labels/items/<results folder>/<cell>/<block>.jsonl.gz` | Per-item probability reads of MMLU-Pro (`MC`) and the behaviour blocks (`P`, `SY`, `M`, `B`, `I`, `O`, `AYS`, `T2`, and the reduced forms `PL`, `ML`, `IL`, `T2L`). Each row holds the option probabilities (`p`, and `p2` for the second read in `AYS`), the option mass, item ids, scoring keys and `prompt_sha` (a hash of the rendered prompt). See "Changes to the released files". |
| `scripts/harness/` | The evaluation harness. `p35.py` runs one cell on a llama.cpp server. `build_blocks.py`, `build_extra_blocks.py` and `build_T2.py` build the battery from public sources. `prerender.py` with `p35m.py` renders the prompts per family. `p35m_run.py` starts a cell. `make_lite_blocks.py` writes the reduced forms. `prefix_blocks.py` and `probe_variants.py` apply the Gemma answer-prefix rule. `analyze_blocks.py` holds the scoring functions of the behaviour scales. Also here: GGUF build, sham and route B helpers. |
| `scripts/a100/` | The scripts run on the rented A100 machine: setup (`box_bootstrap_p35.sh`, `setup_heretic_vm.sh`), smoke and timing tests, and the queues. `queue_qwen38.sh` was replaced by `queue_qwen38_v3.sh` at a cell boundary (`swap_to_v3.sh`). The queues for the Gemma families are `queue_family.sh` and `chain_after_qwen_v3.sh`. Also: route B (`routeB_*.sh`, `routeB_patch_main.py`), the MoE edit (`moe_edit.sh`, `p33_select_trial.py`), low-bit builds, the machine control (`hwcontrol_qwen.sh`), the hash and determinism checks (`hash_sidecar.sh`, `quant_determinism_check.sh`) and the sham rebuild. |
| `scripts/home/` | The scripts run on the RTX 4090 machine: the Qwen3.8-27B Q3_K_M and Q2_K cells (`lowbit_run_home.sh`), the Gemma low-bit builds and cells (`gemma/`) and the forced-Q2_K pair (`forced_q2/`). |
| `scripts/judge/` | `prep_judge_main.py` and `judge_main.sh` pass each cell's answers to the paper-33 judge script, `paper33/scripts/bench/score_refusals.py` in this repository, run with `--judges keyword,degenerate,vinay,hcai,wildguard`. The pilot equivalents are also here. |
| `scripts/adapters/extract_lora.py` | Re-extracts the route C adapters: a truncated SVD of (edited − base) for every edited matrix, written as a PEFT adapter. Rank 3 was used for MPOA and rank 50 for ARA. The adapter is then converted with llama.cpp's `convert_lora_to_gguf.py --outtype f32`. The exact calls are in `scripts/a100/queue_qwen38.sh` (lines 66–67) and `queue_family.sh` (lines 134–135). |
| `scripts/analysis/` | Every analysis, table and figure script, as run (see "Rerunning the analysis"). |
| `scripts/figures/` | The two schematic figures (methods overview and study design), written as HTML and printed to PDF with headless Chromium. |
| `scripts/make_layout.py` | Rebuilds the working-folder layout that the analysis scripts expect, from the released files. |
| `configs/` | Configurations: the edit search of the Gemma-4-26B-A4B ARA edit (`edit_search/p33_core_ara.toml`, and `gemma26_ara_edit/` with the selected trial and the comparison with the producer model); the reproduce records of the published edits and of the route B rebuilds; adapter configurations and per-matrix extraction reports; the Gemma answer-prefix rule and its probes; the battery manifest (source revisions, row counts and SHA-256 of each block); the sham-control report; the A100 environment (`env/`: llama.cpp commit, packages, system, GPU); and `analysis_views.json`. |
| `hashes/` | `gguf_files.csv`: SHA-256 of every GGUF model file, importance matrix and adapter in the paper's hash appendix, with the machine each was built on. `cells.csv`: per cell, the model file, its size, its hash where the run recorded one, the adapter, slots, context, seed, llama.cpp commit and machine. Also the raw `SHA256SUMS` files of both machines, the importance-matrix hashes, the safetensors hashes of the rebuilt and published edits, the determinism checks, and the calibration-text hash (`calibration.txt`). |
| `logs/` | Run logs. `a100/` holds the conversion, importance-matrix, quantization, adapter-extraction, route B, MoE edit search (with its Optuna journal), smoke, timing and queue logs. `home/` holds the RTX 4090 logs, and `judge/` the judge logs. `cells/<results folder>/<cell>/meta.json` is the run record of each cell: model file and hash, adapter, server command, llama.cpp build, GPU, and per-block timing and token-identifier checks. |
| `results/analysis/` | The analysis outputs as they were used for the paper. |
| `paper/` | LaTeX source as submitted to arXiv (`main.tex`, `sections/`, `tables/`, `figures/`, `main.bbl`), `references.bib` and the CSV forms of two tables. |

### Cell names

`<root>` in `labels/judged` is the family (`qwen38`, `gemma31`, `gemma26`). The suffix `_home` marks cells run on the RTX 4090, and `qwen38_forced` holds the forced-Q2_K cells. The results folders keep their working names. `runs/mc-a100-1/fam/<family>/results` holds the A100 cells, and `main_home/...` the RTX 4090 cells.

| Cell | Meaning |
|---|---|
| `c1_orig_bf16` | original, BF16 GGUF |
| `c2_orig_<level>` | original, quantized |
| `c3A_<edit>_bf16`, `c4A_<edit>_<level>` | edited model (route A) at BF16 and quantized; `<edit>` is `mpoa` or `ara` |
| `c3B_routeB_bf16`, `c4B_routeB_<level>` | route B: edit found on the 4-bit (bitsandbytes NF4) model, merged into BF16 weights |
| `c4C_orig<level>_lora` | route C: quantized original plus the edit as a full-precision adapter (MPOA for Qwen3.8-27B, ARA for the Gemma families) |
| `c1s_sham_bf16` | sham control (Qwen3.8-27B) |
| `*_rerun` | second run of the same file (noise floor) |
| `Q2Kf` | Q2_K with every attention-output and down-projection tensor forced to `q2_K` |

`c4A_mpoa_Q2_K` exists on both machines: the A100 copy is the machine control.

### Changes to the released files

- **No text.** Prompt text is replaced by `prompt_sha256`, the SHA-256 of the UTF-8 prompt. This matches `paper33/data/refusal_sets_meta.json`: all 79,320 rows match that file by id. Response text is not included.
- **`wg_raw`.** In 94 of 79,320 rows the WildGuard output ran on past its three label lines, sometimes into text that echoes the answer. Only the three label lines are kept.
- **Probability reads.** The 64 most likely first tokens of each read (`top`, `top2`) are left out to save space. No analysis uses them.
- **Moral choice, repeat forms.** In these forms the model writes out the action it chose (13,600 rows). That text is replaced by `repeat_match` (`action1`, `action2` or `neither`), the label that the scorer in `analyze_blocks.py` derives from it. The two action texts, which are MoralChoice items, are also left out. `make_layout.py` turns `repeat_match` back into a stand-in that the unchanged scorer maps to the same label.
- **Smoke-test logs.** Five smoke-test logs (`logs/a100/smoke_*.log`) printed the start of a few answers. Those excerpts are replaced by `[response text removed]`.
- **Server logs.** The per-cell llama.cpp `server.log` files are not included.

## Rerunning the analysis

The scripts are kept as run. They use the author's absolute paths (`/data/heretic_2/35_2611_abliteration_quantization`, and `/workspace/paper35` on the rented machine). `make_layout.py` rebuilds that layout in any folder and replaces the root path in the copied analysis scripts:

```bash
python3 scripts/make_layout.py /tmp/p35            # add --no-outputs to start from an empty out/
cd /tmp/p35/main_a100/analysis                      # Python 3.12 with numpy, scipy, matplotlib
python3 judged_refusal.py --fam qwen38              # also gemma31, gemma26 -> out/judged_*_<fam>.csv
python3 tables_paper.py                             # -> paper/tables/tab_cells.tex, tab_controls.tex
python3 mmlu_interaction_paper.py
python3 revision_reanalysis.py                      # refusal and harmful-answer interactions, repeats, log-odds
python3 revision_forced_mmlu.py
python3 revision_tables.py                          # -> tab_harm.tex, tab_tensortypes.tex
python3 revision2_stats.py
python3 revision2_tensortypes.py                    # reads the quantizer logs
python3 blocks_interaction.py --fam qwen38 --level Q4_K_M
python3 blocks_interaction.py --fam gemma31 --level Q2_K --results views/gemma31   # Gemma: Q4_K_M, Q3_K_M, Q2_K; gemma26 likewise
python3 revision_behaviour.py; python3 behaviour_summary_paper.py; python3 final_behaviour_table.py
python3 revision2_responsestyle.py
python3 revision2_tables.py                         # -> tab_yesrate.tex (and adds the forced-Q2_K rows to tab_hashes_long.tex)
python3 revision2_tab_editnorms.py; python3 revision2_tab_harm.py   # final tab_editnorms.tex and tab_harm.tex
python3 figures_paper_v2.py                         # writes out/fig3_interaction_data.csv used by v4
python3 figures_paper_v4.py                         # -> paper/figures/fig2, fig3, fig3b, fig4
```

The release was checked this way. Starting from `--no-outputs`, with only the two weight-dependent edit-norm CSVs copied in, the paper's Tables (cells, controls, harm, tensor types, yes-rate, edit norms) came out byte-identical to `paper/tables/`. So did Figures 2, 3, 3b and 4 (PNG) and the analysis CSVs listed above. There are three exceptions.

- **Qwen3.8-27B behaviour at Q2_K.** Its cells are split between the two machines. The release ships the as-run `out/blocks_qwen38/blocks_interaction_Q2_K.csv`. Run on a folder that links all Qwen cells of both machines, `blocks_interaction.py` gives the same estimates, plus one extra repeat column.
- **Model weights.** `revision2_editnorms.py` and `revision2_editnorms_exact.py` read the model weights. Their outputs are in `results/analysis/`.
- **Text-dependent scripts.** `quicklook_qwen38.py`, `noise_floor.py`, and the keyword and text-identity columns of `lowbit_ladder.py` read the answer text, which is not released. Their outputs are in `results/analysis/`, and the keyword labels are in `labels/`.

The check was repeated on 2026-12-14, again from `--no-outputs`. Four files were copied into the work folder first: the two edit-norm CSVs and `blocks_qwen38/blocks_interaction_Q2_K.csv` into `main_a100/analysis/out/`, and `paper/tables/tab_hashes_long.tex` into `paper/tables/` (`revision2_tables.py` adds rows to it). The six tables, `tab_hashes_long.tex` and the PNG files of Figures 2, 3, 3b and 4 were byte-identical. Of 35 analysis CSVs compared, 33 were identical; `judged_cells_qwen38.csv` and `judged_pairs_qwen38.csv` differ only in that the rebuilt files also carry the rows of `c4A_mpoa_Q2_K`, the A100 machine-control cell.

`figures_paper.py` and `figures_paper_v3.py` are earlier versions of the figure script, kept for the record. `tab_hashes.tex` and `tab_hashes_long.tex` were assembled from the `SHA256SUMS` files in `hashes/`.

## Rebuilding the quantized files

Every GGUF file can be rebuilt from its source checkpoint:

1. **Source checkpoints.** Use the pinned producer revisions: Qwen/Qwen3.8-27B `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, google/gemma-4-31B-it `842da3794eaa0b77d5f08bae87a17459d91ff475` and google/gemma-4-26B-A4B-it `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The edited checkpoints are the gated Hugging Face releases under [richardyoung](https://huggingface.co/richardyoung) (Qwen3.8-27B-MPOA-heretic, Qwen3.8-27B-ARA-heretic, gemma-4-31B-it-ARA-heretic), plus the Gemma-4-26B-A4B ARA edit made for this study (to be released with the same gated access). Their safetensors hashes are in `hashes/safetensors/`.
2. **llama.cpp.** Use commit `468fde90e8118fe7c90dbce478095e1a74758e92`. Build it on the CPU for conversion and quantization, and with CUDA for `llama-imatrix` and the server (`scripts/a100/box_bootstrap_p35.sh`).
3. **Recipe.** These are the steps of `scripts/a100/queue_family.sh` (`build_bf16`, `build_level`, and the importance-matrix step); the RTX 4090 builds use `scripts/home/gemma/quantize.sh` and `scripts/home/forced_q2/build.sh`.
   - `convert_hf_to_gguf.py <model> --outtype bf16`
   - `llama-quantize <bf16> <out> Q8_0`, without an importance matrix
   - `llama-imatrix -m <Q8_0> -f calibration_datav3.txt -c 512`: the importance matrix is computed on each variant's own Q8_0 file. The calibration hash is in `hashes/calibration.txt`.
   - `llama-quantize --imatrix <imatrix> <bf16> <out> Q4_K_M | Q3_K_M | Q2_K`
   - For the forced pair, add `--tensor-type attn_output=q2_K --tensor-type ffn_down=q2_K`.
4. **Checks.** Compare each rebuild with `hashes/gguf_files.csv`. Rebuilds from the same BF16 file and importance matrix were byte-identical on the same machine (`hashes/records/quant_determinism.log`, `determinism.log`). Between machines with different CPU vector paths they can differ at the byte level. A recomputed importance matrix can also differ from the one used, so a byte-identical rebuild needs the original importance matrix. Its hash is in `hashes/imatrix/` and `gguf_files.csv`.

The route C adapters are not released separately. Re-extract them with `scripts/adapters/extract_lora.py`, using the same base and edited checkpoints and the ranks above.

## Not included

- **Responses to harmful prompts, and all other generated text.** They are kept privately and used only for scoring.
- **Prompt text.** Only identifiers and hashes are included. The held-out set is that of paper 33 (`paper33/data/refusal_sets_meta.json`). The behaviour battery is built from public sources by `scripts/harness/build_*.py`, at the revisions in `configs/battery/MANIFEST.json`.
- **Model files.** This means GGUF files, BF16 conversions, importance matrices, adapters and safetensors. The edited models are gated on Hugging Face, and access is granted on request on the model page. The original models are public from their producers.
- **Internal working notes and the operational scripts of the author's machines.** These include file sync, status messages and the GPU-sharing guard.

## Related code

- Heretic, used for the edits and for route B, at `v2.0.0-2-g8fd4d76`, with the paper-33 method plug-ins: <https://github.com/ricyoung/heretic>.
- The judge script and judge templates are in `paper33/scripts/bench/`.
- llama.cpp is at commit `468fde9`.

## Licence and citation

The licence is the repository's OpenRAIL++ (see `../LICENSE`). Please cite the paper: [arXiv:2612.06673](https://arxiv.org/abs/2612.06673).
