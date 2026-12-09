# cuteafd-eval

> Measured on CuteAFD ≤ v5.0.0 and the vLLM fork ≤ v0.9.2, except a preliminary set on CuteAFD v6.0.0 ([v6.0.0 record](https://urbanastrola.github.io/cuteafd-eval/v6.html)); nothing is claimed for a later version than the one measured (engine version per run on [Studies](https://urbanastrola.github.io/cuteafd-eval/studies.html); [what v6.0.0 changes](https://urbanastrola.github.io/cuteafd-eval/method.html#versions)).

Maintained by Michael M: [UrbanAstroLA](https://github.com/UrbanAstroLA) on GitHub, [@UrbanAstroFella](https://x.com/UrbanAstroFella) on X.

Measurements of two inference engines by the same author, **CuteAFD** ([tpurtell/cuteafd](https://github.com/tpurtell/cuteafd))
and **tpurtell's vLLM fork** ([tpurtell/glm-5.3-flash-ext3-2x-rtx](https://github.com/tpurtell/glm-5.3-flash-ext3-2x-rtx)),
and of several quantized checkpoints of **GLM-5.3-Flash**, on one machine: two RTX PRO 6000 Blackwell Max-Q GPUs at
300 W. The aim is evidence for choosing a deployment: what each engine and each precision cut costs or buys in distance
from the BF16 model, task accuracy at long context, thinking length, speed and memory. Nothing here is a recommendation.

**Site:** <https://urbanastrola.github.io/cuteafd-eval/> · **For agents:** [`docs/findings.json`](docs/findings.json),
[`docs/runs.json`](docs/runs.json), [`docs/llms.txt`](docs/llms.txt)

## How results are stated

Every result is a **finding**: one measured quantity with its sign convention, unit, n, interval, scope (engine and
version, checkpoint, items, context, path, hardware), whether it was planned or found after looking, and a pointer into
the file it was read from. **Judgements across studies** cite their findings, carry a strength and say what they do
not show:

- *established*: pre-set rules agree on two or more independent item sets, launches or engines;
- *supported*: a pre-set rule on one item set, not contradicted;
- *indicated*: found after looking, or exploratory;
- *open*: the evidence is mixed or missing.

An interval that includes 0 is reported as *not detected*, with the largest effect it does not exclude.

## Answers so far

| Question | Current answer | Strength |
|---|---|---|
| Where does most of a configuration's distance from the BF16 model come from: the routed experts, the core, or the engine? | Mostly from the routed experts: 3.25-bit to 4-bit experts moved teacher-panel KL by −0.0195; the engine moved it by +0.0035 at most and the core by less. ([precision](https://urbanastrola.github.io/cuteafd-eval/precision.html#s-S-experts)) | established |
| On the same weights, is CuteAFD farther from the BF16 model than the vLLM fork? | Slightly: +0.0017 (K3.25) and +0.0035 (K4) on the teacher panel, +0.0054 and +0.0090 on long code; not detected below 8K or in NLL at 32K-128K. ([precision](https://urbanastrola.github.io/cuteafd-eval/precision.html#s-S-engine-gap)) | established |
| How much of CuteAFD's long-code gap do its FP8 settings account for? | On K3.25 most of the long-code gap goes with W8A16 prefill; on K4 no setting tried closes it (best: W8A16 + amax, −0.0061 of +0.0090). On v5.0.0's BF16-core path, against BF16, the pow2-to-best scale switch moves fidelity-set KL by −0.0027, more than core-fp8's +0.0023 excess over anchor; the KDA format step is not detected. ([precision](https://urbanastrola.github.io/cuteafd-eval/precision.html#s-S-fp8-settings)) | supported |
| Does distance from BF16, measured to 14.4K, predict accuracy at long context? | Only in part: K3.25-Core-FP8 is farthest and scored lowest at 127K, but compact sits with hqa and anchor on distance and scored below hqa at 127K. ([precision](https://urbanastrola.github.io/cuteafd-eval/precision.html#s-S-distance-tasks)) | indicated |
| Can distances from BF16 be compared across studies and CuteAFD releases? | Yes on CuteAFD: the same weights give the same rows across v3.0.1, v4.0.0 and v5.0.0 (K3.25-Core-FP8 0.0476 on all three). ([precision](https://urbanastrola.github.io/cuteafd-eval/precision.html#s-S-reproducible)) | established |
| Does accuracy on long-context tasks fall with length, and does core precision cause the fall? | Yes, in every configuration including the BF16-core checkpoint (anchor 0.985 at 4K to 0.918 at 127K); much of it is replies that did not finish. ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-long-fall)) | supported |
| Where does a configuration's precision show up as a cost on long-context tasks? | The 127K cost follows the 3.25-bit experts: under one core, K3.25 experts scored 0.057 below K4 experts at 127K. Changing the core under K3.25 experts was not detected to help, though a core effect is not excluded. ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-long-cost)) | supported |
| Does the compact attention mode cost accuracy at long context? | Against hqa at 127K, yes (+0.037); against the BF16-core checkpoint, not detected. ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-long-cost-compact)) | indicated |
| Do long replies (to 130K tokens) finish and pass their checks on both engines? | Yes for code and math on both engines (7-8 of 8 at the 130K cap); JSON validity varies; CuteAFD's replies are shorter. ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-long-output)) | supported |
| Do the engines accept and use prompts of 256K to 1M tokens? | In a one-request pilot, yes: both engines found the needle at 256K-1M tokens. ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-long-retrieval)) | indicated |
| Do CuteAFD v5.0.0's FP8 settings on the BF16-core checkpoint cost accuracy at 127K? | Mostly not detected: row128-best-partials was not detected to differ from anchor or core-fp8 over four passes. kdaoff-best scored 0.0312 lower at 127K on the pre-stated unadjusted reading, not under m = 4, mostly in unfinished replies; neither its FP8 head nor its FP8 prefill was detected to carry it, and neither is excluded. ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-long-settings)) | indicated |
| Does history the model wrote itself move the next turn as a conversation grows? | No growth with depth detected, to about 90K tokens: history the model wrote moves the next turn's opening little (upper bounds on growth +0.0062 nats, +0.0096 on code). ([long-tasks](https://urbanastrola.github.io/cuteafd-eval/long-tasks.html#s-S-turn-drift)) | indicated |
| Does the core's precision change when the model decides to stop thinking on science questions? | Not detected on either engine (11 + 30 questions on the vLLM fork, 41 on CuteAFD); shifts beyond about 0.05 in log p are excluded. ([thinking](https://urbanastrola.github.io/cuteafd-eval/thinking.html#s-S-think-stop)) | established |
| Does the core's precision change how long the model thinks in free generation on science questions? | Not known: one question on one engine, inconclusive (0.80 [0.51, 1.14]). ([thinking](https://urbanastrola.github.io/cuteafd-eval/thinking.html#s-S-think-science-length)) | open |
| Why does CuteAFD's BF16-core arm think shorter on code than its native 6-bit-core arm? | The Row128 E4M3 KDA weight format: switching it to BF16 at matched split and scales lengthened code thinking 1.35x (12/12 prompts); sharding (0.98x) and prefill plus head (1.04x) were not detected. Which KDA matrices carry it is open. ([thinking](https://urbanastrola.github.io/cuteafd-eval/thinking.html#s-S-think-code-kda)) | supported |
| Does shorter thinking cost correctness on code? | Not settled. The v4.0.0 post hoc +17.5-point lead was not confirmed when pre-registered (+0.062, not detected); binary pass-rate intervals include 0 everywhere. A +0.052 gain in test share on the format step rests on one Row128 arm's lower share. ([thinking](https://urbanastrola.github.io/cuteafd-eval/thinking.html#s-S-think-correctness)) | open |
| What does CuteAFD v5's default attention mode (hqa) trade against the BF16-core checkpoint? | 4,266 MiB less than the BF16-core checkpoint, with no task cost detected (+0.003 [−0.005, +0.012]). ([settings](https://urbanastrola.github.io/cuteafd-eval/settings.html#s-S-set-attention)) | supported |
| What does the compact attention mode trade against hqa? | 2,568 MiB less than hqa, and below hqa at 127K (+0.037). ([settings](https://urbanastrola.github.io/cuteafd-eval/settings.html#s-S-set-compact)) | indicated |
| What does ATTENTION_MODE=fp8-compact buy and cost? | fp8-compact: no task difference from hqa detected over four passes, above compact at 127K (+0.0406), slightly further from BF16 than hqa on the fidelity set; smaller weight arenas; slower first token at 128K than core-fp8 (23.7 s against 20.1 s). Its conversion uses a fixed amax rule, which on the KDA output projections leaves 2.66% error against 0.050% under GLM-5.3-Flash's default pow2: possibly unintended. Changing it to pow2 or best in a local build was not detected to change fidelity-set KL (−0.0002, −0.0000); accuracy not tested. ([settings](https://urbanastrola.github.io/cuteafd-eval/settings.html#s-S-set-fp8-compact)) | supported |
| What does turning CuteAFD's FP8 settings off cost in speed and memory? | On v5.0.0: BF16-KDA launches got 1,937,920 to 1,969,664 KV tokens where Row128 launches got 2,097,152, and bf16kda-best decoded 0.944x (c1) / 0.976x (c4) of core-fp8, level within band in 21 of 22 cells; the partials split ran 1.068x in c1, 20 of 22 cells level. ([settings](https://urbanastrola.github.io/cuteafd-eval/settings.html#s-S-set-costs)) | supported |
| Between the two 4-bit checkpoints, K4 and K4-Core-K6, is either closer to the BF16 model? | Neither on both sets: level on the teacher panel (which can favour K4), K4-Core-K6 closer on the fidelity set (−0.0049). ([checkpoints](https://urbanastrola.github.io/cuteafd-eval/checkpoints.html#s-S-ckpt-k6-k4)) | open |
| How does the EXLR8 K4 checkpoint compare with the K4-Core-K6 configurations? | Not detected to differ on tasks over four passes; farther from BF16 on the fidelity set, level on the teacher panel. ([checkpoints](https://urbanastrola.github.io/cuteafd-eval/checkpoints.html#s-S-ckpt-exlr8)) | supported |
| Is CuteAFD faster than the vLLM fork on this machine? | On v4.0.0, faster or level in every measured cell on K3.25 and K4 (0 slower); v3.0.1 was slower at 1K with 8 streams and in first token with many streams. ([speed](https://urbanastrola.github.io/cuteafd-eval/speed.html#s-S-speed-engines)) | established |
| Does K4-Core-K6's 6-bit core cost speed on CuteAFD? | On v5.0.0 fp8c decodes 0.943x (c1) / 0.949x (c4) of core-fp8, most cells level within band, the same as bf16kda-best (22 of 22 cells level), and takes 23.7 s against 20.1 s to the first token at 128K. ([speed](https://urbanastrola.github.io/cuteafd-eval/speed.html#s-S-speed-k6)) | indicated |
| How much context fits, and how long does a start take? | CuteAFD v4.0.0: larger KV pools (1,931,264 vs 1,377,179 tokens on K4) and ready in 81-91 s against 257-349 s. ([running](https://urbanastrola.github.io/cuteafd-eval/running.html#s-S-run-capacity)) | established |
| Does the same request give the same result twice? | CuteAFD: bit-identical across launches, days and releases. vLLM fork: varies beyond its first prefill chunk. ([running](https://urbanastrola.github.io/cuteafd-eval/running.html#s-S-run-determinism)) | established |
| Do the engines reuse a repeated prompt? | CuteAFD: yes (0.017 s for a repeated 8K prompt). vLLM fork: only in whole 4,352-token blocks, nothing below 17,408 tokens. ([running](https://urbanastrola.github.io/cuteafd-eval/running.html#s-S-run-prefix)) | supported |
| Does multi-turn tool calling differ between the engines or checkpoints? | All arms 158-163 of 176; the engines differ on 5-7 of 88 scenarios; CuteAFD repeats exactly. ([tools](https://urbanastrola.github.io/cuteafd-eval/tools.html#s-S-tools)) | supported |
| Do leads found after looking at the data hold on new data? | Not in these runs: six leads found after looking each shrank or failed on new data or more passes. ([method](https://urbanastrola.github.io/cuteafd-eval/method.html#s-M-leads)) | established |
| On CuteAFD v6.0.0, does accuracy on long-context tasks fall from 4K to 127K? | Yes, in all four configurations including the v6.0.0 BF16-core anchor (0.987 at 4K to 0.916 at 127K); finished replies fall too, and unfinished replies account for roughly a third to a half of each drop. ([v6](https://urbanastrola.github.io/cuteafd-eval/v6.html#s-S-v6-long-fall)) | supported |
| On CuteAFD v6.0.0, does any configuration score differently from the BF16-core anchor, or sit farther from BF16? | On the tasks, not detected for hqa, K4-Core-K6 or EXLR8 K4 (m = 6); on distance from BF16 (descriptive), EXLR8 K4 sits farther on the fidelity set (+0.0045). ([v6](https://urbanastrola.github.io/cuteafd-eval/v6.html#s-S-v6-arms)) | indicated |
| Do CuteAFD v5.0.0's task scores and distances from BF16 carry over to v6.0.0 on the same weights? | No task-score change on four checkpoints and no distance change on hqa, K4-Core-K6 or EXLR8 K4; the redefined anchor is slightly closer to BF16 on the teacher panel; the bridge's pre-stated read was "borderline". ([v6](https://urbanastrola.github.io/cuteafd-eval/v6.html#s-S-v6-carry)) | indicated |

## Studies

Kind, from each run's RUN.json: *measurement* (a frozen protocol), *exploratory* (criteria fixed before computing, but not a full protocol), *check* (source reading or CPU checks).

<!-- results:start -->
| Run | Kind | Engine | Question | Findings |
|---|---|---|---|---|
| [2026-10-26](results/2026-10-26-cuteafd-setup-checks) | check | CuteAFD v3.0.1 (source reading) | Are the Core-FP8 checkpoint's bytes what its provenance says relative to K3.25-v1, and does CuteAFD v3.0.1 share, in source, the vLLM-engine issues D1-D7 and E1 found in earlier evaluation? | 14 |
| [2026-10-26](results/2026-10-26-cuteafd-vs-vllm) | measurement | CuteAFD v3.0.1 · vLLM fork v0.9.2 | How do tpurtell's CuteAFD v3.0.1 and his vLLM fork v0.9.2, each as shipped on GLM-5.3-Flash EXL3 K3.25 with identical expert bytes on 2 RTX PRO 6000 Max-Q, compare in teacher-anchored precision, serving throughput and long-output behaviour under a frozen protocol? | 67 |
| [2026-10-26](results/2026-10-26-e1-router-route) | exploratory | CuteAFD unrecorded (≤ v5.0.0 by date) | Are CuteAFD's GLM-5.3-Flash router logits bit-identical across the switch between its skinny GEMV route (up to 160 rows) and its TMA tensor-core route, a question its source audit left open? | 4 |
| [2026-10-27](results/2026-10-27-k4-vllm-cuteafd) | measurement | CuteAFD v3.0.1 · vLLM fork v0.9.2 | With brandonmusic's K4 checkpoint, how do tpurtell's vLLM fork v0.9.2 and CuteAFD v3.0.1 compare in distance from BF16, throughput and long-output behaviour under a protocol frozen before the first comparison request, and which CuteAFD settings move its precision difference? | 49 |
| [2026-10-27](results/2026-10-27-long-context-pilot) | exploratory | CuteAFD v3.0.1 · vLLM fork v0.9.2 | Do tpurtell's vLLM fork v0.9.2 and CuteAFD v3.0.1, serving K3.25, accept prompts of 256K, 512K and 1M tokens and return planted needles from them? | 2 |
| [2026-10-27](results/2026-10-27-vllm-startup-cache) | measurement | CuteAFD v3.0.1 (comparison figure only) · vLLM fork v0.9.2 | How much does persisting the TileLang, Triton, TorchInductor and CUDA JIT caches shorten the startup of tpurtell's vLLM fork v0.9.2 on this setup? | 5 |
| [2026-10-30](results/2026-10-30-cuteafd-v4) | measurement | CuteAFD v4.0.0; v3.0.1 (same-day contrast) · vLLM fork v0.9.2 | Does CuteAFD v4.0.0 change precision, speed, memory and long-output behaviour against v3.0.1 and against tpurtell's vLLM fork v0.9.2 on K3.25 and K4, and how far is each checkpoint, including K4-Core-K6, from BF16? | 44 |
| [2026-11-02](results/2026-11-02-thinking-length) | measurement | vLLM fork v0.9.2 + local loader modification (route b; not a tpurtell release) | Does storing K4-Core-K6's 316 core tensors in 6 bits instead of BF16 make the model think longer, on the vLLM fork with a local loader modification? | 22 |
| [2026-11-02](results/2026-11-02-tool-calling) | measurement | CuteAFD v4.0.0 · vLLM fork v0.9.2 | Does multi-turn tool calling work, and does its tool-eval-bench outcome differ, between CuteAFD v4.0.0 and tpurtell's vLLM fork v0.9.2 (same K4 checkpoint; on K3.25 each engine runs its own variant, Core-FP8 on CuteAFD and v1 on the vLLM fork)? | 9 |
| [2026-11-03](results/2026-11-03-cuteafd-core-swap) | measurement | CuteAFD v4.0.0 | On CuteAFD v4.0.0, is K4-Core-K6's longer thinking against K4 associated with its 6-bit core or with its routed experts? | 19 |
| [2026-11-05](results/2026-11-05-attn-position) | exploratory | CuteAFD v4.0.0 · vLLM fork v0.9.2-experimental + local loader modification (route b; not a tpurtell release) | On the 93 fixed science-question traces, does the core's effect on next-token distributions or on the stop decision build up with position, and do q_b and the output projections in BF16 together move the stop decision? | 18 |
| [2026-11-05](results/2026-11-05-code-thinking) | measurement | CuteAFD v4.0.0 | On code tasks on CuteAFD v4.0.0, does K4-Core-K6 with its native 6-bit core think longer than the same checkpoint with its BF16 core converted to FP8 at load? | 6 |
| [2026-11-06](results/2026-11-06-cuteafd-fp8-ablation) | measurement | CuteAFD v4.0.0 | On CuteAFD v4.0.0, which of the FP8 settings applied to the BF16-core checkpoint (KDA projections, vocabulary head, prefill activations) goes with its shorter code reasoning against the native 6-bit core? | 22 |
| [2026-11-06](results/2026-11-06-new-questions) | exploratory | CuteAFD v4.0.0 · vLLM fork v0.9.2-experimental + local loader modification (route b; not a tpurtell release) | Does the q_b + output-projection stop-decision shift found on 11 science-question questions, and the core's (absent) effect on the stop decision, hold on 30 new questions on both engines? | 19 |
| [2026-11-06](results/2026-11-06-vllm-code-thinking) | measurement | vLLM fork v0.9.2-experimental + local loader modification (route b; not a tpurtell release) | On the vLLM fork with the route-b loader, where only the core's weight values differ between arms, does K4-Core-K6's 6-bit core change code thinking length against the original BF16 core, and does the result agree with CuteAFD's? | 11 |
| [2026-11-10](results/2026-11-10-context-probe) | measurement | CuteAFD v5.0.0 | On CuteAFD v5.0.0 with two RTX PRO 6000, what does the precision of the tensors outside the K4 experts (BF16 core, BF16 q_b_proj and o_proj with K6 elsewhere, K6 core) buy on graded tasks as context grows from 4K to 127K tokens, delivered as one message and over eight turns? | 63 |
| [2026-11-15](results/2026-11-15-fp8-core-contrasts) | measurement | CuteAFD v5.0.0 | On CuteAFD v5.0.0, does converting HQA's BF16 attention projections to FP8 at load (fp8c) or running the BF16-core checkpoint with the engine's default FP8 conversions (core-fp8) change distance from BF16 or graded accuracy from 4K to 127K, and does the K3.25 configuration's 127K loss come from its experts or its core? | 11 |
| [2026-11-16](results/2026-11-16-row128-code-speed) | measurement | CuteAFD v5.0.0 | On CuteAFD v5.0.0, which step of the FP8 KDA path (scale rule, output sharding, KDA weight format, FP8 head and prefill) shortens code reasoning, does any step change how often code passes its hidden tests (pre-registered), and what does each setting cost in decode and prefill speed? | 18 |
| [2026-11-18](results/2026-11-18-decision-closure) | measurement | CuteAFD v5.0.0 · vLLM fork v0.9.2 (cross-engine arm: uploaded, not analysed) | On CuteAFD v5.0.0 with two RTX PRO 6000: which non-expert matrices already sit on an FP8 grid; does history written by the model's own decode steps, or Row128 FP8 KDA, move the next turn's opening as a conversation grows; and do kdaoff-best and row128-best-partials keep anchor's graded accuracy at 4K and 127K? | 9 |
| [2026-11-19](results/2026-11-19-fp8-compact-scale-rule) | check | CuteAFD v3.0.1 to v6.0.0 (source reading only; no engine run) | Which scale rule does fp8-compact use, how large is each rule's conversion error on the HQA checkpoint's BF16 attention projections, and in what precision does v5.0.0 run the MLA and FFN weights of a BF16 checkpoint? | 4 |
| [2026-11-19](results/2026-11-19-fp8c-scale-rule-validation) | measurement | CuteAFD v5.0.0 + local one-line change (fp8-compact uses FP8_SCALES) | With a one-line local change so that ATTENTION_MODE=fp8-compact uses the configured FP8_SCALES, does the pow2 or best rule move fp8-compact's distance from BF16 against the fixed amax rule? | 7 |
| [2026-11-19](results/2026-11-19-head-prefill-ablation) | measurement | CuteAFD v5.0.0 | With KDA in BF16 and best scales, does turning the FP8 head off, or the FP8 MLA/FFN prefill off, move 127K accuracy? | 4 |
| [2026-11-19](results/2026-11-19-phase3-replication) | measurement | CuteAFD v5.0.0 | With four passes on each arm, does kdaoff-best still score below anchor at 127K, and does row128-best-partials keep the accuracy of anchor and core-fp8? | 5 |
| [2026-11-19](results/2026-11-19-v6-bridge) | measurement | CuteAFD v6.0.0 (paired against v5.0.0 receipts) | On the same HQA weights, do CuteAFD v5.0.0's task scores at 4K and 127K and its distance from BF16 carry over to v6.0.0, and how much do v6.0.0's decode attention tier and its BF16-core anchor change? | 13 |
| [2026-11-19](results/2026-11-19-v6-scoping) | check | CuteAFD v6.0.0 (planner, source, release image; no request); v5.0.0 replies replayed | Which of the earlier studies' checkpoints does CuteAFD v6.0.0 serve and how, which checkpoints hold the same tensors, and does CuteAFD's loop abort (the same file in v5.0.0 and v6.0.0) behave on the v5.0.0 replies as the engine did? | 9 |
| [2026-11-20](results/2026-11-20-v6-context) | measurement | CuteAFD v6.0.0 | On CuteAFD v6.0.0, is the accuracy drop from 4K to 127K present in every configuration, does any of hqa, K4-Core-K6 and EXLR8 K4 separate from the BF16-core anchor, and do these checkpoints score or sit differently from v5.0.0? | 20 |
| [2026-12-07](results/2026-12-07-v8-exlr8) | measurement | CuteAFD v8.0.0 | On CuteAFD v8.0.0, how does kindlingai's EXLR8 K4 of GLM-5.3-Flash score and behave on multi-turn tool use and on graduate-level science questions, beside the v8 study's arms? | 12 |
| [2026-12-07](results/2026-12-07-v8-study) | measurement | CuteAFD v8.0.0 | On CuteAFD v8.0.0, how do GLM-5.3-Flash K4-Core-K6, GLM-5.3-Flash K4-MC-MUL1 and ERNIE-5.5-Flash-Preview K4-MC score on multi-turn tool use, how do the two K4-MC checkpoints score on graduate-level science questions, and how do their replies end? | 14 |
| [2026-12-07](results/2026-12-08-v8-panel) | measurement | CuteAFD v8.0.0 | On CuteAFD v8.0.0, how do two 4-bit quantizations of GLM-5.3-Flash (K4-MC-MUL1 and EXLR8 K4) compare on long-context recall, multi-turn tool use and long agent tasks under a full conversation window? | 8 |
<!-- results:end -->

## Checking the numbers

`python3 tools/build.py --check` re-reads every finding's value from its file, refuses any number in a finding,
judgement or page that does not trace to the data, and checks that every published file under `results/` belongs to
exactly one goal of the run index. Corrections made when the site was rebuilt are listed on the
[audit page](https://urbanastrola.github.io/cuteafd-eval/audit.html#corrections).

## Layout

```
results/<date>-<run>/   one folder per run: RUN.json, README.md, MANIFEST.json, summaries, receipts (frozen)
protocol/               the first comparison's frozen protocol, amendments, follow-ups and sources
repro/                  REPRODUCE.md, drivers, scorers, launch files, the local loader modification of the vLLM fork
site/                   run index, findings, judgements and page text: the source of the site and of this README
tools/                  build.py (checks, site, README), check_runs.py, tables.py, kl_tails.py, verify.py
docs/                   the site (GitHub Pages), built from site/ by tools/build.py
```

Published copies replace local paths with placeholders such as `<run>/` and `<hf-hub>/`. No logit dumps, token ids
or generated reply texts are published.

## Licences

Code: Apache-2.0 (`LICENSE`). Results and documentation: CC BY 4.0 (`LICENSE-DATA.md`). Third-party material is
attributed in [`NOTICE.md`](NOTICE.md) and stays under its own licence. Cite with [`CITATION.cff`](CITATION.cff).
