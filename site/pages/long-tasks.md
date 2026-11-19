# Long tasks: long prompts and long replies

:::answer
**Accuracy on graded long-context tasks falls with length in every configuration**, the BF16-core checkpoint included
(*supported*); much of the fall is replies that did not finish. **Precision showed as a task cost at 127K, for some
configurations**: K3.25-Core-FP8 against three 4-bit-expert configurations (*supported*), a cost that follows the
3.25-bit experts under a shared core (a core contribution is not excluded), and compact against hqa but not against the BF16-core checkpoint (*indicated*);
nothing was detected at 4K and 16K. **CuteAFD v5.0.0's FP8 settings on the BF16-core checkpoint** were mostly not detected to cost 127K accuracy; kdaoff-best scored 0.031 lower on the pre-stated unadjusted reading; neither its FP8 head nor its FP8 prefill was detected to carry it, and neither is excluded (*indicated*). **History the model wrote itself**: no growth with depth was detected in the next turn's distribution, to about 90K tokens (*indicated*).
**Long replies to 130K tokens finish and pass** their code and math checks on both engines (*supported*, 8 replies per
cell). Prompts of 256K-1M tokens were accepted and used in a one-request pilot (*indicated*).
:::

## Accuracy against length {#fall}

{{synthesis S-long-fall}}

## Where precision costs accuracy {#cost}

{{synthesis S-long-cost}}

{{synthesis S-long-cost-compact}}

{{synthesis S-long-settings}}

How far each configuration is from BF16, and whether that distance predicts these results, is on the
[precision page](precision.html#tasks).

## Long replies {#long-output}

{{synthesis S-long-output}}

## Multi-turn history {#turns}

{{synthesis S-turn-drift}}

## Very long prompts {#long-prompts}

{{synthesis S-long-retrieval}}

## Not measured {#limits}

- Real documents or tasks other than the synthetic join, ledger and trace items at long context.
- Accuracy at long context on the vLLM fork: the graded long-context study ran on CuteAFD v5.0.0 only.
- Long replies with intervals: 8 replies per cell.
- Graded multi-turn tasks: the multi-turn check scored distributions, not answers.

## Changes {#changes}

- **2026-11-19** Two judgements: FP8 settings on the BF16-core checkpoint at 127K, and multi-turn history to about 90K tokens ([results/2026-11-18-decision-closure](studies.html#2026-11-18-decision-closure), [replication](studies.html#2026-11-19-phase3-replication), [head/prefill](studies.html#2026-11-19-head-prefill-ablation)).
- **2026-11-19** Where the K3.25 cost sits: under one core, K3.25 experts score below 4-bit experts at 127K; changing
  the core under K3.25 experts was not detected to help ([results/2026-11-15-fp8-core-contrasts](studies.html#2026-11-15-fp8-core-contrasts)).
- **2026-11-13** Rebuilt on findings. Long-reply results from three runs are now one judgement with its basis; loop
  counts follow the audit's rule throughout. The earlier page is in the repository history.
