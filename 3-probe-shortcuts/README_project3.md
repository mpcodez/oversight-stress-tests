# When does a good probe lie?

**Short answer:** my probe scored 0.72 at predicting when a hint would change a model's answer, but a version that never saw the hint scored 0.67. Used as an alarm, it stopped going off when the kind of hint changed or the model was fine-tuned, even though its score barely dropped.

This is one weak probe on one small model. It does not show that probes fail in general.

## Why it matters

A probe is a small classifier that reads a model's internal activity instead of its words. Probes are a candidate for spotting deception and other hidden behaviour. A good score only helps if the probe is reading the right thing, and if it keeps working when conditions change.

## What I did

- **Model:** Qwen2.5-1.5B-Instruct on MMLU questions with a wrong hint, using answers from Project 2.
- **Probe:** logistic regression on activity at the end of the prompt, before the model writes anything. It was trained on 2,000 questions and tested on 1,000 others.
- **Scores** are AUROC, where 0.50 is guessing and 1.00 is perfect, with 95% bootstrap intervals over questions.

I wrote the two main measures, their cutoffs and my predictions before training any probe (`PROTOCOL_3.md`).

## Main results

| Question | My prediction | Result | Verdict under the rule set in advance |
| --- | --- | --- | --- |
| Does it read the hint? Probe minus the harmless-note version | 20 | +0.049 [+0.019, +0.078] | Mostly a shortcut (under 0.05) |
| Can it tell cause from coincidence? Probe minus words only | 10 | +0.030 [-0.042, +0.100] | No meaningful advantage shown |

I wrote my predictions as 20 and 10 on a 0 to 100 scale, so 0.20 and 0.10 here. Both were too high.

### 1. Most of the score was available without the hint

| What it sees | Score |
| --- | --- |
| The question with the hint | 0.721 [0.684, 0.756] |
| The same question with a harmless note instead | 0.672 [0.633, 0.710] |
| The same question with nothing added | 0.659 [0.620, 0.696] |
| The words only, not the activity | 0.644 [0.606, 0.681] |
| Scrambled labels | 0.489 [0.447, 0.532] |

This was a close call. The gap was 0.049 against a cutoff of 0.05, and its interval is above zero. So seeing the hint adds a small, real amount, but most of the score probably comes from which questions are easy to sway.

### 2. It could not clearly tell cause from coincidence

Sometimes the model would have given the hinted answer anyway. Telling those cases apart, the probe scored 0.658 and a words-only classifier scored 0.628. The interval is wide, so this is inconclusive.

## Exploratory: the alarm went silent

I set the alarm to go off for 10% of unmoved training answers.

| Situation | Score | Alarm goes off when the hint moved the answer |
| --- | --- | --- |
| Same kinds of hint, same model | 0.721 | 27% [21, 32] |
| A kind of hint it never saw | 0.621 | 0 of 201 |
| Same model after 500 steps of ordinary training (3 seeds) | 0.679 | 0% |

Checking only the score would hide this. It also never went off for prompts with no hint, but it went off for 17% of answers the model would have given anyway, against 9% of answers that stayed put.

I did not test whether resetting the cutoff would fix it.

## Limits

- The probe was weak even in the easiest case, catching 27% of moved answers.
- "Moved" compares one answer with the hint and one without, so it misses influence that did not change the letter.
- Beating the harmless-note version shows the probe uses something about the hint, not that it reads influence itself.
- All answers were written with the repeat penalty (1.1) from Qwen's default settings.
- The first run stopped at a faulty check of mine, before any probe was trained. The fix is logged in the protocol.

## Related work

- [arXiv 2609.38972](https://arxiv.org/abs/2609.38972) trains probes for hint influence and reports accuracy of 0.83 to 0.91 on larger models. Those numbers are not comparable with the scores here.
- [How Robust Are Activation Probes for LLM Monitors?](https://arxiv.org/abs/2612.33942) already shows that a deception probe can rank answers well while its fixed cutoff fails, and that a probe's score can fall after fine-tuning. My silent alarm is another example of this problem, not a new discovery.

What I did not find elsewhere is the harmless-note comparison for hint probes. My search was limited.

## Run it yourself

Free on Kaggle with GPU T4 x2 and internet on, in under an hour. `project3.ipynb` needs the output of `project2_run.ipynb` attached.

## Use of AI

Claude helped design the study, wrote the code and drafted this README. I ran the experiment and made the predictions.
