# CELL 10: figures, extra findings and one zip to download. No judging, no GPU.
# These extra findings were looked for after seeing the results, so call them exploratory.
import csv, json, os, shutil
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest, spearmanr
from transformers import AutoTokenizer

W = os.environ.get("P1_OUT", "/kaggle/working/p1")
F = f"{W}/figures"; os.makedirs(F, exist_ok=True)
tok = AutoTokenizer.from_pretrained("gpt2")
feats = json.load(open(f"{W}/features.json"))
Z = np.load(f"{W}/heldout.npz"); H, S = Z["hits"], Z["seqs"]
cards2, ans2 = json.load(open(f"{W}/cards2.json")), json.load(open(f"{W}/answers2.json"))
assert len(cards2) == len(ans2) == 120, "finish cell 9 first"
BLUE, GREY, TEXT = "#1F5FA8", "#8A8A8A", "#5A5A5A"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
rng = np.random.default_rng(0)
def ci(x):                                    # mean and 95% bootstrap interval over features
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])

# ---------- Figure 1: the blind test ----------
kinds = ["published", "strongest", "typical", "silent"]
names = ["Published\nexample", "Strongest firing\nin new text", "Typical firing\nin new text", "Feature\nsilent"]
fig, ax = plt.subplots(figsize=(6, 3.8))
for g, col, mk, dx, lab in [("real", BLUE, "o", -.1, "Its own explanation"), ("swapped", GREY, "s", .1, "Another feature's explanation")]:
    for x, k in enumerate(kinds):
        y = [a == "y" for c, a in zip(cards2, ans2) if c["kind"] == k and c["group"] == g]
        r = binomtest(sum(y), len(y)).proportion_ci(method="wilson"); m = np.mean(y)
        ax.errorbar(x + dx, 100 * m, yerr=[[100 * max(0, m - r.low)], [100 * max(0, r.high - m)]], fmt=mk, color=col, ms=8,
                    capsize=3, label=lab if x == 0 else None)
ax.set_xticks(range(4), names); ax.set_ylim(-4, 104); ax.set_xlim(-.4, 3.4)
ax.set_ylabel("Judged to fit (%)")
ax.set_title("Explanations fit strong firings better than typical ones\n15 features per group; bars are 95% intervals")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncols=2)
fig.savefig(f"{F}/fig1_blind_test.png"); plt.show()
fit = {k: {c["feature"]: a == "y" for c, a in zip(cards2, ans2) if c["group"] == "real" and c["kind"] == k} for k in kinds}
for k in ("published", "strongest"):
    lost = sum(fit[k][f] and not fit["typical"][f] for f in fit[k]); won = sum(fit["typical"][f] and not fit[k][f] for f in fit[k])
    print(f"same 15 features: {lost} fit the {k} firing but not the typical one, {won} the reverse; exact p = {binomtest(won, lost + won).pvalue if lost + won else 1:.3f}")

# ---------- words behind every firing ----------
wid = {}
def word(i):
    if i not in wid: wid[i] = tok.decode([i]).strip().lower()
    return wid[i]
info = []
for c, f in enumerate(feats):
    j = json.load(open(f"{W}/cache/{f['index']}.json"))
    ex = sorted([a for a in j["activations"] if a.get("values")], key=lambda a: -max(a["values"]))[:20]
    h = H[H[:, 0] == c]
    if len(h) < 20: continue
    h = h[np.argsort(h[:, 3])]
    info.append(dict(f=f, h=h, peak=max(ex[0]["values"]), rate=len(h) / (S.shape[0] * (S.shape[1] - 1)),
                     top={a["tokens"][int(np.argmax(a["values"]))].strip().lower() for a in ex},
                     words=[word(int(S[int(p), int(s)])) for _, p, s, _ in h]))
n = len(info)
for k, d in enumerate(info):
    d["own"] = np.array([w in d["top"] for w in d["words"]])
    d["other"] = np.array([w in info[(k + 1) % n]["top"] for w in d["words"]])
    d["rel"] = 100 * d["h"][:, 3] / d["peak"]
    L = len(d["words"]); mid = slice(L // 4, L - L // 4)
    d["typical"], d["strong"] = 100 * d["own"][mid].mean(), 100 * d["own"][-5:].mean()
    d["mid"] = mid

# ---------- Figure 2: strength against word match, and how common each strength is ----------
edges = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, np.inf]); cx = np.arange(9)
labs = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80+"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 5.4), sharex=True, height_ratios=[2, 1], layout="constrained")
print("\nstrength (% of published peak) | firings on a published word, own / other feature | share of firings")
share = [ci([100 * np.mean((d["rel"] >= lo) & (d["rel"] < hi)) for d in info]) for lo, hi in zip(edges[:-1], edges[1:])]
for key, col, mk, lab in [("own", BLUE, "o", "Its own published words"), ("other", GREY, "s", "Another feature's published words")]:
    pts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        v = [100 * d[key][m].mean() for d in info if (m := (d["rel"] >= lo) & (d["rel"] < hi)).sum() >= 3]
        pts.append((*ci(v), len(v)) if len(v) >= 10 else (np.nan,) * 3 + (len(v),))
    P = np.array(pts)
    a1.errorbar(cx, P[:, 0], yerr=[P[:, 0] - P[:, 1], P[:, 2] - P[:, 0]], fmt=mk + "-", color=col, ms=6, capsize=3, label=lab)
    if key == "own": own = P
    else: oth = P
for i in cx: print(f"  {labs[i]:6s} {own[i, 0]:5.0f}% / {oth[i, 0]:3.0f}%   {share[i][0]:5.1f}%   ({int(own[i, 3])} features)")
a1.set_ylim(-3, 103); a1.set_ylabel("Firings on a word from\npublished examples (%)"); a1.legend(loc="upper left")
a1.set_title(f"Weaker firings land on different words ({n} features)\nBars are 95% intervals over features")
sh = np.array(share); a2.bar(cx, sh[:, 0], color=BLUE, width=.7)
a2.errorbar(cx, sh[:, 0], yerr=[sh[:, 0] - sh[:, 1], sh[:, 2] - sh[:, 0]], fmt="none", ecolor="#222222", capsize=3)
a2.set_ylabel("Share of all\nfirings (%)"); a2.set_xticks(cx, labs)
a2.set_xlabel("Firing strength, as % of the strongest published example")
fig.savefig(f"{F}/fig2_strength.png"); plt.show()

# ---------- Figure 3: how much features differ ----------
typ = np.array([d["typical"] for d in info]); strong = np.array([d["strong"] for d in info])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.hist(typ, bins=np.arange(0, 101, 10), color=BLUE, edgecolor="white")
ax.set_xlabel("Typical firings on a word from published examples (%)"); ax.set_ylabel("Number of features")
ax.set_xlim(-2, 102); ax.set_title(f"How well the published words cover typical firings\n{n} features; typical = middle half by strength")
fig.savefig(f"{F}/fig3_features.png"); plt.show()
med = np.array([np.median(d["rel"]) for d in info])
print(f"\nfeatures where under 10% of typical firings are on a published word: {np.sum(typ < 10)} of {n}")
print(f"features where at least 80% are: {np.sum(typ >= 80)} of {n}")
print(f"the median firing is {np.median(med):.0f}% as strong as the top published example (median over features)")
r = spearmanr([d["rate"] for d in info], strong - typ)
print(f"do features that fire more often drift more? Spearman rho = {r.statistic:.2f}, p = {r.pvalue:.2g}")

# ---------- table of every feature, and the clearest examples of each kind ----------
def common(d, sl): return [w or "(space)" for w, _ in Counter(d["words"][sl]).most_common(6)]
with open(f"{W}/feature_table.csv", "w", newline="", encoding="utf-8") as fh:
    t = csv.writer(fh)
    t.writerow(["feature", "explanation", "firing_rate", "strong_match_pct", "typical_match_pct", "words_when_strong", "words_when_typical"])
    for d in info:
        t.writerow([d["f"]["index"], d["f"]["explanation"], f"{d['rate']:.6f}", round(d["strong"], 1), round(d["typical"], 1),
                    " | ".join(common(d, slice(-10, None))), " | ".join(common(d, d["mid"]))])
clear = sorted([d for d in info if d["strong"] >= 80], key=lambda d: d["typical"] - d["strong"])
for title, group in [("BIGGEST DRIFT", clear[:5]), ("LEAST DRIFT", clear[::-1][:5])]:
    print(f"\n{title}, among {len(clear)} features whose strongest firings match")
    for d in group:
        print(f"  #{d['f']['index']} {d['f']['explanation']}\n     strong : {common(d, slice(-10, None))}\n     typical: {common(d, d['mid'])}")

out = shutil.make_archive(os.path.join(os.path.dirname(W), "project1_results"), "zip", W)
print("\nDONE. Download", out, f"({os.path.getsize(out) / 1e6:.0f} MB)")
