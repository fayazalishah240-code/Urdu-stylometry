# -*- coding: utf-8 -*-
"""
Computational Stylometric Analysis: Ghalib, Faiz & Ahmad Faraz
"""

import os, re, csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 1. Load & Clean ───────────────────────────────────────────────────────────

def load(filepath):
    with open(filepath, encoding='utf-8') as f:
        raw = f.read()
    lines = []
    for line in raw.split('\n'):
        line = line.strip()
        if re.match(r'^\d+\.?$', line):   # skip poem-number lines
            continue
        if line:
            lines.append(line)
    return lines

def tokenize(lines):
    tokens = []
    for line in lines:
        line = line.lower()
        line = re.sub(r'[^\w\s\-]', ' ', line)
        words = [w for w in line.split()
                 if not w.isdigit() and len(w) > 1]
        tokens.extend(words)
    return tokens

# ── 2. Metrics ────────────────────────────────────────────────────────────────

def metrics(tokens, lines):
    total  = len(tokens)
    freq   = Counter(tokens)
    unique = len(freq)
    ttr    = unique / total if total else 0

    # Mean Segmental TTR (50-word windows)
    seg = 50
    segs = [tokens[i:i+seg] for i in range(0, total - seg, seg)]
    msttr = np.mean([len(set(s))/len(s) for s in segs]) if segs else ttr

    avg_wlen = np.mean([len(w) for w in tokens]) if tokens else 0

    hapax       = [w for w, c in freq.items() if c == 1]
    hapax_ratio = len(hapax) / unique if unique else 0

    line_lens = []
    for ln in lines:
        ws = [w for w in ln.split() if not w.isdigit() and len(w) > 1]
        if ws:
            line_lens.append(len(ws))
    avg_llen = np.mean(line_lens) if line_lens else 0

    m1 = total
    m2 = sum(c**2 for c in freq.values())
    yules_k = 10000*(m2 - m1)/(m1**2) if m1 else 0

    return {
        'Total Words'    : total,
        'Unique Words'   : unique,
        'TTR'            : round(ttr, 4),
        'MSTTR'          : round(msttr, 4),
        'Avg Word Length': round(avg_wlen, 3),
        'Hapax Count'    : len(hapax),
        'Hapax Ratio'    : round(hapax_ratio, 4),
        'Avg Line Length': round(avg_llen, 3),
        "Yule's K"       : round(yules_k, 2),
        'Top20'          : freq.most_common(20),
        'freq'           : freq,
    }

# ── 3. Run ────────────────────────────────────────────────────────────────────

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POETS = {
    'Ghalib'     : os.path.join(BASE, 'data', 'ghalib',      'ghalib_poems.txt'),
    'Faiz'       : os.path.join(BASE, 'data', 'faiz',        'faiz_poems.txt'),
    'Ahmad Faraz': os.path.join(BASE, 'data', 'ahmad_faraz', 'ahmad_faraz_poems.txt'),
}

results    = {}
all_tokens = {}
all_lines  = {}

print("=" * 55)
print("  STYLOMETRIC ANALYSIS - GHALIB / FAIZ / AHMAD FARAZ")
print("=" * 55)

for poet, path in POETS.items():
    lns  = load(path)
    toks = tokenize(lns)
    m    = metrics(toks, lns)
    results[poet]    = m
    all_tokens[poet] = toks
    all_lines[poet]  = lns
    print(f"\n--- {poet} ---")
    for k, v in m.items():
        if k not in ('Top20', 'freq'):
            print(f"   {k:<20}: {v}")

# ── 4. Vocabulary overlap ─────────────────────────────────────────────────────

vocabs     = {p: set(t) for p, t in all_tokens.items()}
poet_names = list(POETS.keys())

print("\n--- Vocabulary Overlap (Jaccard Similarity) ---")
overlap_matrix = {}
for i, a in enumerate(poet_names):
    for b in poet_names[i+1:]:
        shared  = vocabs[a] & vocabs[b]
        jaccard = len(shared) / len(vocabs[a] | vocabs[b])
        overlap_matrix[(a, b)] = round(jaccard, 4)
        print(f"   {a} & {b}: {len(shared)} shared words  |  Jaccard = {jaccard:.4f}")

print("\n--- Words Unique to Each Poet ---")
unique_vocab = {}
for p in poet_names:
    others = set()
    for p2 in poet_names:
        if p2 != p:
            others |= vocabs[p2]
    uniq = vocabs[p] - others
    unique_vocab[p] = uniq
    sample = sorted(list(uniq))[:8]
    print(f"   {p}: {len(uniq)} unique words  (e.g. {', '.join(sample)})")

# ── 5. Save CSVs ─────────────────────────────────────────────────────────────

OUT = os.path.join(BASE, 'output')
os.makedirs(OUT, exist_ok=True)

# Main results table
keys = ['Total Words','Unique Words','TTR','MSTTR',
        'Avg Word Length','Hapax Count','Hapax Ratio',
        'Avg Line Length',"Yule's K"]
with open(os.path.join(OUT, 'stylometric_results.csv'), 'w',
          newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Poet'] + keys)
    for p, m in results.items():
        w.writerow([p] + [m[k] for k in keys])

# Top-20 words
with open(os.path.join(OUT, 'top20_words.csv'), 'w',
          newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Rank',
                'Ghalib','Ghalib_Freq',
                'Faiz','Faiz_Freq',
                'AhmadFaraz','AhmadFaraz_Freq'])
    tops = {p: results[p]['Top20'] for p in poet_names}
    for i in range(20):
        row = [i+1]
        for p in poet_names:
            if i < len(tops[p]):
                row += [tops[p][i][0], tops[p][i][1]]
            else:
                row += ['', '']
        w.writerow(row)

# Unique vocabulary
with open(os.path.join(OUT, 'unique_vocab.csv'), 'w',
          newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Poet','Unique_Word_Count','Sample_Words'])
    for p in poet_names:
        sample = ', '.join(sorted(list(unique_vocab[p]))[:15])
        w.writerow([p, len(unique_vocab[p]), sample])

print(f"\n✓ CSVs saved to: {OUT}")

# ── 6. Figures ────────────────────────────────────────────────────────────────

COLORS = ['#12386E', '#B8251F', '#1A7A4A']
matplotlib.rcParams.update({'font.family': 'serif', 'font.size': 10})

# Figure 1 — Six-panel metrics comparison
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle(
    'Computational Stylometric Analysis\nGhalib · Faiz · Ahmad Faraz',
    fontsize=14, fontweight='bold')

metrics_to_plot = [
    ('TTR',             'Type-Token Ratio',              'TTR',           0.003),
    ('MSTTR',           'Mean Segmental TTR',            'MSTTR',         0.003),
    ('Avg Word Length', 'Average Word Length (chars)',   'Characters',    0.05),
    ('Hapax Ratio',     'Hapax Legomena Ratio',          'Ratio',         0.003),
    ('Avg Line Length', 'Average Line Length (words)',   'Words/line',    0.05),
    ("Yule's K",        "Yule's K  (lower = richer)",   "Yule's K",      0.2),
]

for ax, (key, title, ylabel, gap) in zip(axes.flat, metrics_to_plot):
    vals = [results[p][key] for p in poet_names]
    bars = ax.bar(poet_names, vals, color=COLORS, width=0.5, edgecolor='white')
    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.tick_params(axis='x', labelsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + gap,
                f'{v}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
fig.savefig(os.path.join(OUT, 'fig1_metrics.png'), dpi=200, bbox_inches='tight')
print("✓ Saved: fig1_metrics.png")

# Figure 2 — Top 15 words per poet
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 6))
fig2.suptitle('Top 15 Most Frequent Words per Poet',
              fontsize=13, fontweight='bold')

for idx, (poet, color) in enumerate(zip(poet_names, COLORS)):
    top    = results[poet]['Top20'][:15]
    words  = [w for w, c in top]
    counts = [c for w, c in top]
    ax2    = axes2[idx]
    bars2  = ax2.barh(range(len(words)), counts,
                       color=color, alpha=0.85, edgecolor='white')
    ax2.set_yticks(range(len(words)))
    ax2.set_yticklabels(words, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_title(poet, fontweight='bold', fontsize=12, color=color)
    ax2.set_xlabel('Frequency')
    for bar, c in zip(bars2, counts):
        ax2.text(bar.get_width() + 0.1,
                 bar.get_y() + bar.get_height()/2,
                 str(c), va='center', fontsize=8)

plt.tight_layout()
fig2.savefig(os.path.join(OUT, 'fig2_top_words.png'), dpi=200, bbox_inches='tight')
print("✓ Saved: fig2_top_words.png")

# Figure 3 — Vocabulary overlap heatmap
n      = len(poet_names)
matrix = np.eye(n)
for i, a in enumerate(poet_names):
    for j, b in enumerate(poet_names):
        if i != j:
            shared  = vocabs[a] & vocabs[b]
            jaccard = len(shared) / len(vocabs[a] | vocabs[b])
            matrix[i][j] = round(jaccard, 4)

fig3, ax3 = plt.subplots(figsize=(7, 6))
im = ax3.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
ax3.set_xticks(range(n)); ax3.set_yticks(range(n))
ax3.set_xticklabels(poet_names, fontsize=11)
ax3.set_yticklabels(poet_names, fontsize=11)
ax3.set_title('Vocabulary Overlap — Jaccard Similarity',
              fontweight='bold', fontsize=13)
plt.colorbar(im, ax=ax3)
for i in range(n):
    for j in range(n):
        ax3.text(j, i, f'{matrix[i][j]:.3f}',
                 ha='center', va='center', fontsize=13, fontweight='bold',
                 color='white' if matrix[i][j] > 0.6 else 'black')
plt.tight_layout()
fig3.savefig(os.path.join(OUT, 'fig3_vocab_overlap.png'), dpi=200, bbox_inches='tight')
print("✓ Saved: fig3_vocab_overlap.png")

# Figure 4 — Unique vocabulary bar
fig4, ax4 = plt.subplots(figsize=(7, 5))
uniq_counts = [len(unique_vocab[p]) for p in poet_names]
bars4 = ax4.bar(poet_names, uniq_counts, color=COLORS, width=0.5, edgecolor='white')
ax4.set_title('Words Unique to Each Poet\n(not used by either other poet)',
              fontweight='bold')
ax4.set_ylabel('Number of unique words')
ax4.set_ylim(0, max(uniq_counts)*1.25)
for bar, v in zip(bars4, uniq_counts):
    ax4.text(bar.get_x()+bar.get_width()/2,
             bar.get_height()+2, str(v),
             ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
fig4.savefig(os.path.join(OUT, 'fig4_unique_vocab.png'), dpi=200, bbox_inches='tight')
print("✓ Saved: fig4_unique_vocab.png")


# ── 7. Bootstrap CIs for MSTTR ────────────────────────────────────────────────

import random
random.seed(42)
np.random.seed(42)

def bootstrap_msttr(tokens, seg=50, n_boot=2000):
    segs = [tokens[i:i+seg] for i in range(0, len(tokens)-seg, seg)]
    if len(segs) < 2:
        return None, None
    boot_means = []
    for _ in range(n_boot):
        sample = [segs[random.randint(0, len(segs)-1)] for _ in segs]
        boot_means.append(np.mean([len(set(s))/len(s) for s in sample]))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(lo, 4), round(hi, 4)

print("\n--- MSTTR Bootstrap 95% CIs (2,000 resamples) ---")
msttr_cis = {}
for poet in poet_names:
    lo, hi = bootstrap_msttr(all_tokens[poet])
    msttr_cis[poet] = (lo, hi)
    print(f"   {poet}: MSTTR = {results[poet]['MSTTR']}  [95% CI: {lo}, {hi}]")

# ── 8. Radif word length analysis ─────────────────────────────────────────────

print("\n--- Radif / High-frequency word length analysis ---")
for poet in poet_names:
    freq = results[poet]['freq']
    top10 = [w for w, c in freq.most_common(10)]
    top10_lens = [len(w) for w in top10]
    all_lens = [len(w) for w in all_tokens[poet]]
    print(f"   {poet}: overall avg word len = {np.mean(all_lens):.3f}  |  "
          f"top-10 words avg len = {np.mean(top10_lens):.3f}  |  "
          f"top-10: {', '.join(top10[:5])}")

# ── 9. Hyphen-split word length ────────────────────────────────────────────────

print("\n--- Word length WITH hyphen splitting ---")
for poet in poet_names:
    split_tokens = []
    for tok in all_tokens[poet]:
        split_tokens.extend(tok.split('-'))
    split_tokens = [t for t in split_tokens if len(t) > 1]
    print(f"   {poet}: {np.mean([len(t) for t in split_tokens]):.3f} chars/word  "
          f"(vs {results[poet]['Avg Word Length']:.3f} without splitting)")

# Save CI results
with open(os.path.join(OUT, 'msttr_bootstrap_ci.csv'), 'w',
          newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Poet','MSTTR','CI_lower','CI_upper'])
    for p in poet_names:
        lo, hi = msttr_cis[p]
        w.writerow([p, results[p]['MSTTR'], lo, hi])

print("\n" + "="*55)
print("  ALL ANALYSIS COMPLETE")
print("  Outputs in: " + OUT)
print("="*55)
