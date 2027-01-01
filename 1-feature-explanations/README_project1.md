# Do published explanations of a model's internals hold up on new text?

**Short answer:** they usually fit a feature's strongest firings, but often not its ordinary ones. In a small blind test, published explanations fit 13 of 15 strongest firings in new text, but only 6 of 15 typical firings.

This is a small check with one human judge, not a new method.

## Why it matters

A sparse autoencoder (SAE) splits a language model's internal state into thousands of "features". People look up what a feature means by reading a short explanation that another AI wrote. If an explanation only describes the most extreme examples, it can look right and still miss most of what the feature does.

## What I did

- **Features:** 300 random features from the GPT-2 small SAE `gpt2-small-res-jb`, layer 8, each with its explanation from [Neuronpedia](https://www.neuronpedia.org).
- **New text:** [FILL IN: number printed by step 4] passages from `NeelNanda/pile-10k`, 127 tokens each.
- **Blind test:** I read snippets with one word marked and judged whether the explanation fit it. I wasn't told whether the feature had really fired.
- **Control:** half of the features were shown with another feature's explanation.

**My prediction before judging:** real explanations would score 0.5 in the first round, which is guessing. They scored 0.51. I made no separate prediction for the second round.

## Results

### 1. Explanations fit strong firings, and often miss typical ones

"Typical" means the median firing by strength. There were 15 features in each column.

| Snippet | Own explanation fits | Another feature's explanation fits |
| --- | --- | --- |
| Neuronpedia's top example | 14 of 15 | 1 of 15 |
| Strongest firing in new text | 13 of 15 | 1 of 15 |
| Typical firing in new text | 6 of 15 | 1 of 15 |
| Feature silent | 0 of 15 | 3 of 15 |

Compared on the same 15 features:

- 8 fit the published example but not the typical firing, and none did the reverse (exact McNemar p = 0.008).
- 8 fit the strongest new firing but not the typical one, and 1 did the reverse (p = 0.039, borderline given two tests).

![Blind test](figures/fig1_blind_test.png)

### 2. Most firings are far weaker than the published examples

The median firing was 5% as strong as the top published example. About 68% of firings were below 10% of that peak. At that strength, 14% landed on a word from the feature's 20 strongest published examples, compared with 80% for the strongest firings. Another feature's words matched about 1% of the time.

![Firing strength](figures/fig2_strength.png)

### 3. This affects most features, not a few

For 186 of 300 features, fewer than 10% of typical firings landed on a published word. For 13 of 300, at least 80% did.

![Differences between features](figures/fig3_features.png)

### 4. Different words don't always mean a wrong explanation

| Feature | Explanation | Words when strong | Words when typical | My reading |
| --- | --- | --- | --- | --- |
| 13781 | mentions of individuals named Kevin | kevin | illus, cuc, kg, will, vince, okin | Explanation no longer fits |
| 8208 | mentions of the religion Islam | islam, mecca, muslims | din, islamic, allah, muslims, ramadan | Explanation still fits |
| 23056 | words or phrases related to specific entities | b | b, -, ba, bi | Same words, but the explanation is poor throughout |

So word matching is only a rough guide. The blind test is the main result.

## The first round failed

I first judged 320 snippets from 40 other features. Real explanations scored 0.51 and swapped ones 0.53, where 0.50 is guessing. That round had no snippets where an explanation should obviously fit, so a low score could have meant bad explanations, weak firings or hasty judging. I added the published examples and ran the second round on 30 new features. I designed it after seeing the first result.

## Limits

- One judge, 15 features per group, one layer of one small model.
- With 15 features, the true rate for typical firings could be roughly 20% to 64% (95% interval).
- A few of my answers were inconsistent. I left them unchanged.
- Results 2 to 4 are exploratory. I chose those analyses after seeing the first results.
- **Weak firings may not matter much.** Some could be noise with little effect on the model. I did not test whether they change its output.
- The new text comes from a different dataset than the published examples, which may account for part of the gap.

## Related work

- [Open Source Automated Interpretability for Sparse Autoencoder Features](https://www.lesswrong.com/posts/AhG3RJ6F5KvmKmAkd/open-source-automated-interpretability-for-sparse) reported that explanations written only from top examples come out narrow. This project is a small human check of that point.
- [Are Single-Token Sparse Autoencoder Features Causally Necessary?](https://arxiv.org/html/2607.20596v1) compares single-token features with their Neuronpedia explanations.

## Run it yourself

It runs free on Kaggle with no API key.

1. Import `project1.ipynb`. Set the accelerator to GPU T4 x2 and turn the internet on.
2. Run the cells in order. Restart the session after the install cell.
3. The two judging cells ask for y or n. To reuse my answers, put `answers.json` and `answers2.json` in `/kaggle/working/p1` first.

Versions: `sae-lens` 6.59.1, `transformer-lens` 3.9.0. Seeds are fixed in the code.

## Files

| File | What it holds |
| --- | --- |
| `project1.ipynb` | All code, with outputs |
| `features.json` | The 300 features and their explanations |
| `cards.json`, `answers.json` | Round 1 snippets and my answers |
| `cards2.json`, `answers2.json` | Round 2 snippets and my answers |
| `heldout.npz` | Every firing in the new text |
| `feature_table.csv` | Words and match rates for each feature |
| `cache/` | Raw Neuronpedia responses |

## Use of AI

Claude helped design the study, wrote the code and drafted this README. I ran it and made all 440 judgments myself.
