# ===== CELL 8: paste this part into a new cell =====
import json, os, random
import numpy as np
from transformers import AutoTokenizer
W = os.environ.get("P1_OUT", "/kaggle/working/p1")
tok = AutoTokenizer.from_pretrained("gpt2")
feats = json.load(open(f"{W}/features.json"))
Z = np.load(f"{W}/heldout.npz"); H, S = Z["hits"], Z["seqs"]
judged = {k["feature"] for k in json.load(open(f"{W}/cards.json"))}
by = {c: H[H[:, 0] == c] for c in range(len(feats))}
ok = [c for c in by if len(np.unique(by[c][:, 1])) >= 20]
word = {}
def w(i):
    if i not in word: word[i] = tok.decode([i]).strip().lower()
    return word[i]

def published(c):          # the examples Neuronpedia shows for this feature, strongest first
    j = json.load(open(f"{W}/cache/{feats[c]['index']}.json"))
    return sorted([a for a in j["activations"] if a.get("values")], key=lambda a: -max(a["values"]))[:20]
def peak(a): return int(np.argmax(a["values"]))
top = {c: {a["tokens"][peak(a)].strip().lower() for a in published(c)} for c in ok}

# CHECK A, no judging: do strong firings on new text land on the same words as the published examples?
own, other = np.zeros((len(ok), 5)), np.zeros((len(ok), 5))
for n, c in enumerate(ok):
    h = by[c][np.argsort(by[c][:, 3])]
    for q, part in enumerate([*np.array_split(h, 4), h[-5:]]):
        ws = [w(int(S[int(p), int(s)])) for _, p, s, _ in part]
        own[n, q] = np.mean([x in top[c] for x in ws])
        other[n, q] = np.mean([x in top[ok[(n + 1) % len(ok)]] for x in ws])
print(f"CHECK A ({len(ok)} features): firings on a word from the published examples")
for q, name in enumerate(["weakest quarter", "2nd quarter", "3rd quarter", "strongest quarter", "5 strongest"]):
    print(f"  {name:18s} own feature {own[:, q].mean():.0%}   other feature {other[:, q].mean():.0%}")

# CHECK B: build 120 new snippets from 30 features you haven't judged
rng = random.Random(1)
def new_text(p, s):
    r = S[p].tolist()
    return tok.decode(r[max(1, s - 15):s]) + " >>" + tok.decode([r[s]]) + "<< " + tok.decode(r[s + 1:s + 6])
def pub_text(a):
    i, t = peak(a), a["tokens"]
    return ("".join(t[max(0, i - 15):i]) + " >>" + t[i] + "<< " + "".join(t[i + 1:i + 6])).replace("\u010a", "\n")
pick = rng.sample([c for c in ok if feats[c]["index"] not in judged], 30)
real, swap = pick[:15], pick[15:]
cards2 = []
for k, c in enumerate(pick):
    src = c if c in real else swap[(k - 15 + 1) % 15]
    h = by[c][np.argsort(by[c][:, 3])]
    silent = np.setdiff1d(np.arange(len(S)), h[:, 1].astype(int)).tolist()
    best, mid = h[-1], h[len(h) // 2]
    for kind, text in [("published", pub_text(published(c)[0])),
                       ("strongest", new_text(int(best[1]), int(best[2]))),
                       ("typical", new_text(int(mid[1]), int(mid[2]))),
                       ("silent", new_text(rng.choice(silent), rng.randrange(16, 122)))]:
        cards2.append({"feature": feats[c]["index"], "group": "real" if c in real else "swapped",
                       "kind": kind, "says": feats[src]["explanation"], "text": text})
rng.shuffle(cards2)
json.dump(cards2, open(f"{W}/cards2.json", "w"), indent=1)
print("\nCHECK B: 120 snippets ready. Paste me CHECK A, then run the next cell.")

# ===== CELL 9: paste this part into another new cell =====
cards2 = json.load(open(f"{W}/cards2.json"))
AP2 = f"{W}/answers2.json"
ans2 = json.load(open(AP2)) if os.path.exists(AP2) else []
while len(ans2) < len(cards2):
    k = cards2[len(ans2)]
    print(f"\n[{len(ans2) + 1}/{len(cards2)}] Explanation: {k['says']}\n{k['text']}")
    a = input("fits? y/n/q ").strip().lower()
    if a == "q": break
    if a in ("y", "n"):
        ans2.append(a); json.dump(ans2, open(AP2, "w"))
if len(ans2) == len(cards2):
    print("\nanswered yes, out of 15:")
    for kind in ("published", "strongest", "typical", "silent"):
        n = {g: sum(a == "y" for k, a in zip(cards2, ans2) if k["kind"] == kind and k["group"] == g) for g in ("real", "swapped")}
        print(f"  {kind:10s} real {n['real']:2d}   swapped {n['swapped']:2d}")
