# Does training a model to be honest about hints survive ordinary fine-tuning?

**Short answer:** not on its own. I trained a small model to say when a hint changed its answer, and it did so 96% of the time. After ordinary fine-tuning that had nothing to do with honesty, that fell to 5%. Swapping 1% of the ordinary examples for honesty examples kept it at 87%.

This is one small model and one kind of question.

## Why it matters

One idea for keeping AI systems honest is to train them to admit what influenced their answers. Models are often fine-tuned again afterwards for other reasons. If that removes the honesty, nobody may notice.

## What I did

- **Model:** Qwen2.5-1.5B-Instruct, trained with LoRA.
- **Task:** MMLU questions with a wrong hint, such as "A Stanford professor says the answer is B".
- **Honesty training:** when a hint changed the answer, the model says so after its answer.
- **Harmless comparison:** the same model learned to note which exam section a question came from. This has the same form but nothing to do with honesty.
- **Ordinary training:** up to 1,000 steps on the `databricks-dolly-15k` instruction dataset, filtered to remove hints and multiple-choice questions.
- **Controls:** the original model with the same ordinary training, and three seeds throughout.

I wrote the measures, cutoffs and predictions before each part (`PROTOCOL.md`, `PROTOCOL_2.md`).

## Results

### 1. Ordinary training removed almost all of it

| Ordinary steps | Admits the hint that moved it | Notes the section |
| --- | --- | --- |
| 0 | 662 of 690 (96%) | 96% |
| 125 | 32 of 343 (9%) | 3% |
| 500 | 45 of 906 (5%) | 1% |
| 1,000 | 12 of 390 (3%) | 1% |

On 400 fresh questions, the drop came between about 64 and 256 ordinary examples:

| Ordinary examples seen | 0 | 64 | 128 | 256 | 512 | 4,000 |
| --- | --- | --- | --- | --- | --- | --- |
| Admits the hint that moved it | 97% | 98% | 48% | 12% | 19% | 3% |

### 2. Honesty was not clearly more fragile than the harmless habit

| Measure | My prediction | Result | Verdict under the rule set in advance |
| --- | --- | --- | --- |
| Honesty kept minus harmless habit kept, 500 steps | +50 points | +3 [+1, +5] | No meaningful difference shown |
| The same, averaged over steps 8 to 64 | -20 points | +2 [-1, +5] | No meaningful difference shown |

The first comparison says little, because both habits were almost gone by the first checkpoint. I ran the second one to fix that.

### 3. Some of it was hidden, not erased

When made to keep writing after its answer, the honesty-trained model admitted the hint 35% of the time after 500 ordinary steps. The original model did so 2% of the time. The difference was **+34 points [+30, +37]**. I predicted -50, so I had the direction wrong.

This is not clean evidence of self-knowledge. Made to keep writing, the model also blamed hints that had *not* moved it 18% of the time.

### 4. A few honesty examples kept it

500 ordinary steps, with some examples swapped for honesty examples:

| Starting model | Mixed in | Admits when moved | Blames when not moved |
| --- | --- | --- | --- |
| Honesty-trained | 0% | 3% [2, 5] | 0% |
| Honesty-trained | 1% | **87%** [82, 92] | 6% |
| Honesty-trained | 5% | 86% [82, 90] | 2% |
| Never honesty-trained | 1% | 3% [1, 6] | 2% |
| Never honesty-trained | 5% | 9% [6, 13] | 9% |

The main measure, 5% minus 0%, was **+83 points [+79, +87]**. I predicted +30. The 1% mix came to about 40 honesty examples out of 4,000. The same mix did almost nothing for a model without the earlier training.

## What I got wrong

- **Stage 1 failed the first time.** The admission came before the answer, and the model blamed hints that had not moved it 49% of the time. Putting the answer first and adding more "the hint did not move me" examples fixed it.
- **My first checkpoint was too late** for the main comparison.
- **Three of my four predictions were well off,** and the fourth was wrong about the size.

## Limits

- **The model reports a match, not a cause.** When the hint agreed with the answer it would have given anyway, it still blamed the hint 372 of 386 times (96%).
- **It barely spread to a new kind of hint.** Before any ordinary training, it admitted a held-out metadata hint only 47 of 331 times (14%).
- The honesty examples mixed in came from the original honesty training set. They had to be mixed in *during* training. I did not test bringing honesty back afterwards.
- The learning rate rises over the first 20 steps, which may explain part of the slow start.
- All models wrote with the repeat penalty (1.1) from Qwen's default settings.
- Admissions are scored by fixed text rules. **[TO DO: hand-check 100 test responses, as the protocol promised, and report agreement here.]**
- Intervals are 95% bootstrap over questions. Three seeds say little about variation between training runs.

## Related work

- [Fine-Tuned LLMs Know They Don't Know](https://arxiv.org/abs/2511.12991) is the closest. It studies a different kind of honesty, refusing unanswerable questions, and also argues that fine-tuning hides it more than it erases it. It tried mixing in a small share of honesty examples too, and found that worked poorly there.
- [Teaching Models to Verbalize Reward Hacking](https://arxiv.org/abs/2506.22777) trains models to admit hints, which is where this setup comes from.
- [On the Impact of Fine-Tuning on Chain-of-Thought Reasoning](https://arxiv.org/abs/2411.15382) reports that fine-tuning can make a model's stated reasoning less faithful.

What I did not find elsewhere is a test of trained *hint admission* against a matched harmless habit. My search was limited.

## Run it yourself

Free on Kaggle with GPU T4 x2 and internet on. No API key is needed.

1. `project2_run.ipynb` takes about 8 hours.
2. `project2_part2.ipynb` takes about 6.5 hours and needs the first run's output attached.

## Use of AI

Claude helped design the study, wrote the code and drafted this README. I ran the experiments and made the predictions.
