# Thinking length: what changes how long the model thinks

:::answer
**On code, the Row128 E4M3 format of CuteAFD's KDA projections shortens reasoning** (*supported*): switched to
BF16 at matched settings, code reasoning ran 1.35 times as long, while output sharding and the FP8 head and prefill
were not detected to change it. On the vLLM fork the core's stored precision
changed nothing detectable. **On science questions, the core's precision was not detected to change the stop
decision on either engine** (*established*), but **how long the model thinks in free generation there is not known**
(*open*: one question, one engine). **Whether shorter thinking costs correctness is open**; an earlier post hoc lead was not confirmed
when pre-registered.
:::

The science-question runs use a public multiple-choice benchmark; its name appears only in those runs' files.
Thinking length is measured as reasoning tokens or characters per reply, with distinct seeds per repeat.

## Code: the FP8 KDA setting {#code}

{{synthesis S-think-code-kda}}

## Science questions: the stop decision {#stop-decision}

{{synthesis S-think-stop}}

## Science questions: free-generation length {#science-length}

{{synthesis S-think-science-length}}

## Does shorter thinking cost correctness? {#correctness}

{{synthesis S-think-correctness}}

## A lead that did not repeat {#lead}

A layout lead on the vLLM fork (two attention projection groups in BF16) was found after looking at 11 questions and
tested on 30 new ones, where it was not detected; see [leads that did not repeat](method.html#s-M-leads).

## Not measured {#limits}

- Free-generation length on science questions beyond one question, and on CuteAFD at all.
- Which matrices inside CuteAFD's Row128 KDA path (the gates, or q/k/v/o) carry the code result.
- Other prompt families than code and science questions.

## Changes {#changes}

- **2026-11-19** Code: the KDA result is now split into steps on v5.0.0 ([results/2026-11-16-row128-code-speed](studies.html#2026-11-16-row128-code-speed)):
  switching the Row128 weight format to BF16 lengthened reasoning (1.348); the pow2-to-best scale switch shortened it
  slightly (0.928 [0.884, 0.976]); output sharding and the FP8 head and prefill were not detected to change it.
  Corrected: the post hoc all-tests-pass lead (+17.5 points) was not confirmed under pre-registration
  ([corrections](audit.html#c44)). This entry first said the other steps "do not" change it ([corrections](audit.html#c46)).
- **2026-11-13** Rebuilt on findings. Corrected: the earlier page said neither thinking length nor the stop decision
  changes with the core, "on 41 questions and both engines". The stop decision was measured on both engines; free
  generation on science questions was one question on one engine, inconclusive ([corrections](audit.html#c01)).
