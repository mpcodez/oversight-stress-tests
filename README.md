# Oversight stress tests

Three small experiments on whether the tools we use to check language models hold up.

People want to know what is going on inside AI models, and whether the models are being straight with them. There are tools for this, such as labels for a model's internal features, training that makes models admit what influenced them, and probes that read a model's activity. I tested one example of each on small open models, using free Kaggle GPUs.

**What I found overall:** each one looked good in the setting it was built for, and got worse when I changed something ordinary.

| Project | Question | Looked good | After an ordinary change |
| --- | --- | --- | --- |
| [1. Feature explanations](1-feature-explanations/) | Do published labels for GPT-2's features fit new text? | Fit 13 of 15 strongest firings | Fit 6 of 15 typical firings |
| [2. Honesty training](2-honesty-training/) | Does a model trained to admit hints stay honest after more training? | Admitted 96% of hints that moved it | Admitted 5% after 500 steps of ordinary fine-tuning |
| [3. Probe shortcuts](3-probe-shortcuts/) | Does a probe for hint influence read the hint, and keep working? | Alarm caught 27% of moved answers | Caught 0 of 201 with a new kind of hint |

Three more details matter:

- **Project 2 also has a hopeful result.** Swapping 1% of the ordinary training examples for honesty examples kept admissions at 87%. The same swap did almost nothing for a model that never had the honesty training.
- **Project 3's probe was weak from the start.** It scored 0.72, where 0.50 is guessing. A version that never saw the hint scored 0.67.
- **Project 3's alarm result is exploratory.** It was not one of the two main measures.

Each folder has its own README with full results, mistakes, limits and related work.

## How far to trust this

- **Small scale.** The models are GPT-2 small and Qwen2.5-1.5B-Instruct. I don't know whether these results hold for larger ones.
- **Predictions.** I wrote down a prediction for every main measure before seeing its result, and most were wrong. They are reported as written. I kept them in a local file and did not publish them in advance, so there is no public timestamp to prove the order.
- **Rules set in advance.** Projects 2 and 3 had written protocols with fixed measures and cutoffs, which are included here. Later changes are logged in them.
- **Parts of this are known.** Related work has already reported similar problems with fine-tuning and with probe cutoffs. Each README says what overlaps and what I did not find elsewhere.

## Run it yourself

Everything runs free on Kaggle with GPU T4 x2 and the internet turned on. No API key is needed.

| Notebook | Time | Needs |
| --- | --- | --- |
| `project1.ipynb` | Depends on how fast you judge | Nothing |
| `project2_run.ipynb` | About 8 hours | Nothing |
| `project2_part2.ipynb` | About 6.5 hours | Output of `project2_run.ipynb` |
| `project3.ipynb` | Under an hour | Output of `project2_run.ipynb` |

## Use of AI

Claude helped design the studies, wrote the code and drafted the READMEs. I ran the experiments, made the predictions and made all 440 blind judgments in Project 1.
