# -*- coding: utf-8 -*-
"""
Urdu Poetry Stylometry — Analysis v3
Adds: MATTR per poem, poem-length correlations, Cliff's delta, epsilon-squared,
Holm correction on chi-sq tests, direct compound-token count, single-char audit.
"""

import os, re, csv, random
from collections import Counter
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

BASE  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POETS = {
    'Ghalib'     : os.path.join(BASE, 'data', 'ghalib',      'ghalib_poems.txt'),
    'Faiz'       : os.path.join(BASE, 'data', 'faiz',        'faiz_poems.txt'),
    'Ahmad Faraz': os.path.join(BASE, 'data', 'ahmad_faraz', 'ahmad_faraz_poems.txt'),
}
OUT = os.path.join(BASE, 'output')
os.makedirs(OUT, exist_ok=True)
COLORS = ['#12386E', '#B8251F', '#1A7A4A']

# ── 1. Load ────────────────────────────────────────────────────────────────────

def split_into_poems(filepath):
    with open(filepath, encoding='utf-8') as f:
        raw = f.read()
    poems, current = [], []
    for line in raw.split('\n'):
        s = line.strip()
        if re.match(r'^\d+\.?\s*$', s):
            if current:
                poems.append(current)
                current = []
        elif s:
            current.append(s)
    if current:
        poems.append(current)
    return poems

def tokenize_full(lines_or_text):
    text = ' '.join(lines_or_text) if isinstance(lines_or_text, list) else lines_or_text
    text = text.lower()
    text_clean = re.sub(r'[^\w\s\-]', ' ', text)
    all_raw = text_clean.split()
    # Track single-char removals separately
    removed = [w for w in all_raw if len(w) == 1]
    kept    = [w for w in all_raw if not w.isdigit() and len(w) > 1]
    return kept, removed

# ── 2. MATTR ──────────────────────────────────────────────────────────────────

def mattr(tokens, window=30):
    n = len(tokens)
    if n < window:
        V = len(set(tokens))
        return V / n if n > 0 else 0
    ttrs = [len(set(tokens[i:i+window])) / window
            for i in range(n - window + 1)]
    return np.mean(ttrs)

# ── 3. Per-poem metrics ────────────────────────────────────────────────────────

def poem_metrics(tokens):
    n    = len(tokens)
    if n == 0:
        return None
    freq = Counter(tokens)
    V    = len(freq)
    ttr  = V / n
    awl  = np.mean([len(w) for w in tokens])
    # hyphen-split length
    split_toks = []
    for t in tokens:
        split_toks.extend(t.split('-'))
    split_toks = [s for s in split_toks if len(s) > 1]
    awl_split = np.mean([len(s) for s in split_toks]) if split_toks else awl
    # compound token count (tokens containing a hyphen)
    compound_n   = sum(1 for t in tokens if '-' in t)
    compound_rate = compound_n / n * 1000
    hapax = sum(1 for c in freq.values() if c == 1)
    hrat  = hapax / V if V else 0
    mat   = mattr(tokens, window=30)
    return dict(n=n, V=V, ttr=round(ttr,4), mattr=round(mat,4),
                awl=round(awl,3), awl_split=round(awl_split,3),
                compound_rate=round(compound_rate,2),
                hapax=hapax, hrat=round(hrat,4), freq=freq)

# ── 4. Load all data ───────────────────────────────────────────────────────────

poet_names   = list(POETS.keys())
all_poems    = {}
all_tokens   = {}
all_removed  = {}

print("=" * 62)
print("  URDU STYLOMETRY v3")
print("=" * 62)

single_char_global = Counter()
for poet, path in POETS.items():
    poem_list = split_into_poems(path)
    entries, flat, removed_flat = [], [], []
    for i, lines in enumerate(poem_list):
        toks, rem = tokenize_full(lines)
        m = poem_metrics(toks)
        if m:
            entries.append({'lines': lines, 'tokens': toks,
                            'metrics': m, 'num': i+1})
        flat.extend(toks)
        removed_flat.extend(rem)
        single_char_global.update(rem)
    all_poems[poet]   = entries
    all_tokens[poet]  = flat
    all_removed[poet] = removed_flat
    print(f"\n{poet}: {len(entries)} poems, {len(flat)} tokens")

# ── 5. Single-char token audit ────────────────────────────────────────────────

print("\n--- Single-character tokens removed (global) ---")
for char, cnt in single_char_global.most_common(15):
    print(f"   '{char}': {cnt}")

# ── 6. Poem-length analysis ───────────────────────────────────────────────────

print("\n--- Poem-length statistics (tokens per poem) ---")
poem_lengths = {}
for poet in poet_names:
    lens = [e['metrics']['n'] for e in all_poems[poet]]
    poem_lengths[poet] = lens
    print(f"  {poet}: median={np.median(lens):.1f}  "
          f"IQR=[{np.percentile(lens,25):.1f},{np.percentile(lens,75):.1f}]  "
          f"min={min(lens)}  max={max(lens)}")

# Spearman correlations: poem length vs metrics
print("\n--- Spearman correlations (poem length vs metric) ---")
spearman_results = {}
for poet in poet_names:
    lens   = poem_lengths[poet]
    ttrs   = [e['metrics']['ttr']   for e in all_poems[poet]]
    mattrs = [e['metrics']['mattr'] for e in all_poems[poet]]
    hrats  = [e['metrics']['hrat']  for e in all_poems[poet]]
    r_ttr,  p_ttr  = stats.spearmanr(lens, ttrs)
    r_mat,  p_mat  = stats.spearmanr(lens, mattrs)
    r_hrat, p_hrat = stats.spearmanr(lens, hrats)
    spearman_results[poet] = {
        'ttr'  : (round(r_ttr,3),  round(p_ttr,3)),
        'mattr': (round(r_mat,3),  round(p_mat,3)),
        'hrat' : (round(r_hrat,3), round(p_hrat,3)),
    }
    print(f"  {poet}:")
    print(f"    len vs TTR   : r={r_ttr:.3f}  p={p_ttr:.3f}")
    print(f"    len vs MATTR : r={r_mat:.3f}  p={p_mat:.3f}")
    print(f"    len vs hapax : r={r_hrat:.3f}  p={p_hrat:.3f}")

# ── 7. Metric arrays ──────────────────────────────────────────────────────────

metric_keys = ['ttr', 'mattr', 'awl', 'hrat']
data = {poet: {k: [e['metrics'][k] for e in all_poems[poet]]
               for k in metric_keys}
        for poet in poet_names}

# ── 8. Kruskal-Wallis + epsilon-squared ───────────────────────────────────────

N_total = sum(len(all_poems[p]) for p in poet_names)
k_groups = len(poet_names)

print("\n--- Kruskal-Wallis H test + epsilon-squared ---")
kw_results = {}
for k in metric_keys:
    groups = [data[p][k] for p in poet_names]
    H, p   = stats.kruskal(*groups)
    # epsilon-squared: (H - k + 1) / (N - k), clamped to 0
    eps2   = max(0.0, (H - k_groups + 1) / (N_total - k_groups))
    kw_results[k] = (round(H,3), round(p,4), round(eps2,3))
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'ns'))
    print(f"  {k:8s}: H={H:.3f}, p={p:.4f} {sig}, eps2={eps2:.3f}")

# ── 9. Pairwise Mann-Whitney + Holm + Cliff's delta ───────────────────────────

PAIRS = [('Ghalib','Faiz'),('Ghalib','Ahmad Faraz'),('Faiz','Ahmad Faraz')]

def cliffs_delta(x, y):
    n1, n2 = len(x), len(y)
    gt = sum(1 for xi in x for yi in y if xi > yi)
    lt = sum(1 for xi in x for yi in y if xi < yi)
    return round((gt - lt) / (n1 * n2), 3)

print("\n--- Pairwise Mann-Whitney U + Holm + Cliff's delta ---")
mw_results = {}
for k in metric_keys:
    raw_p, U_vals, delta_vals = [], [], []
    for a, b in PAIRS:
        U, p = stats.mannwhitneyu(data[a][k], data[b][k], alternative='two-sided')
        d    = cliffs_delta(data[a][k], data[b][k])
        raw_p.append(p); U_vals.append(U); delta_vals.append(d)
    # Holm correction
    order  = np.argsort(raw_p)
    holm_p = [0.0] * len(raw_p)
    prev   = 0.0
    for rank, idx in enumerate(order):
        corrected       = min(raw_p[idx] * (len(raw_p) - rank), 1.0)
        holm_p[idx]     = max(corrected, prev)
        prev            = holm_p[idx]
    mw_results[k] = list(zip(PAIRS, U_vals, raw_p, holm_p, delta_vals))
    print(f"\n  {k}:")
    for (a,b), U, rp, hp, d in mw_results[k]:
        mag = 'L' if abs(d)>=0.474 else ('M' if abs(d)>=0.33 else ('S' if abs(d)>=0.147 else 'N'))
        sig = '***' if hp<0.001 else ('**' if hp<0.01 else ('*' if hp<0.05 else 'ns'))
        print(f"    {a} vs {b}: U={U:.0f}, p_Holm={hp:.4f} {sig}, d={d:+.3f} ({mag})")

# ── 10. Matched-token downsampling (corrected language) ───────────────────────

TARGET = len(all_tokens['Ahmad Faraz'])
N_ITER = 1000
print(f"\n--- Equal-token subsampling (target={TARGET}, {N_ITER} iterations) ---")
ds_ttr  = {poet: [] for poet in poet_names}
ds_hrat = {poet: [] for poet in poet_names}

for _ in range(N_ITER):
    for poet in poet_names:
        sample = random.sample(all_tokens[poet], TARGET)
        freq   = Counter(sample)
        V      = len(freq)
        ds_ttr[poet].append(V / TARGET)
        hapax  = sum(1 for c in freq.values() if c == 1)
        ds_hrat[poet].append(hapax / V if V else 0)

for label, arr_map in [('TTR', ds_ttr), ('Hapax Ratio', ds_hrat)]:
    print(f"  {label}:")
    for poet in poet_names:
        arr = sorted(arr_map[poet])
        uniq = len(set(round(v,6) for v in arr))
        if uniq == 1:
            print(f"    {poet}: {arr[0]:.4f}  [rarefaction — no interval; corpus = target size]")
        else:
            lo, hi = np.percentile(arr,[2.5,97.5])
            print(f"    {poet}: {np.median(arr):.4f}  [95% PI: {lo:.4f}, {hi:.4f}]")

# ── 11. Radif / frequent-content-word sensitivity ─────────────────────────────

FUNCTION_WORDS = {
    'hai','haiñ','thā','thī','the','thīñ','se','ke','kī','kā','ko',
    'meñ','ne','par','bhī','to','nahīñ','na','jo','aur','ki','kab',
    'ek','ab','gar','yā','vo','is','us','un','ye','voh','kyā','phir',
    'nā','yah','lekin','agar','jab','tab','sab','kuch','aisā',
}
print("\n--- Frequent-content-word sensitivity analysis ---")
radif_ttrs  = {poet: [] for poet in poet_names}
radif_hrats = {poet: [] for poet in poet_names}
for poet in poet_names:
    for e in all_poems[poet]:
        top_w = next((w for w, _ in e['metrics']['freq'].most_common()
                      if w not in FUNCTION_WORDS and len(w) > 2), None)
        filtered = [t for t in e['tokens'] if t != top_w]
        m = poem_metrics(filtered)
        if m:
            radif_ttrs[poet].append(m['ttr'])
            radif_hrats[poet].append(m['hrat'])
for label, arr_map in [('TTR', radif_ttrs),('Hapax_Ratio', radif_hrats)]:
    ranked = sorted([(p, np.median(arr_map[p])) for p in poet_names], key=lambda x:-x[1])
    print(f"  {label}: "+' > '.join(f"{p}({v:.4f})" for p,v in ranked))

# ── 12. Grammatical features + Holm correction ────────────────────────────────

TARGET_WORDS = {
    'Past-tense (thā/thī/the/thīñ)':
        ['thā','thī','the','thīñ'],
    'Pronoun I (maiñ)'  : ['maiñ'],
    'Pronoun we (ham)'  : ['ham'],
    'Pronoun your (tirā/tirī)': ['tirā','tirī'],
    'Vocative (ai)': ['ai'],
    'Heart (dil)'  : ['dil'],
}

print("\n--- Grammatical features + Holm correction ---")
feat_raw_p = []
feat_data  = []
for label, word_list in TARGET_WORDS.items():
    counts = [sum(all_tokens[p].count(w) for w in word_list) for p in poet_names]
    totals = [len(all_tokens[p]) for p in poet_names]
    obs    = np.array([[c, t-c] for c,t in zip(counts,totals)])
    try:
        chi2, p, dof, _ = stats.chi2_contingency(obs)
    except ValueError:
        chi2, p = 0.0, 1.0
    rates  = [round(c/t*1000,1) for c,t in zip(counts,totals)]
    feat_raw_p.append(p)
    feat_data.append({'label':label,'counts':counts,'rates':rates,'chi2':chi2,'p':p})

# Holm correction
order_f  = np.argsort(feat_raw_p)
holm_f   = [0.0]*len(feat_raw_p)
prev     = 0.0
for rank, idx in enumerate(order_f):
    corrected  = min(feat_raw_p[idx]*(len(feat_raw_p)-rank),1.0)
    holm_f[idx]= max(corrected,prev)
    prev = holm_f[idx]

TOTALS = [len(all_tokens[p]) for p in poet_names]
for i, row in enumerate(feat_data):
    hp  = holm_f[i]
    sig = '***' if hp<0.001 else ('**' if hp<0.01 else ('*' if hp<0.05 else 'ns'))
    # check minimum expected cell count
    n_feat = sum(row['counts'])
    N_all  = sum(TOTALS)
    min_exp = min(n_feat * t / N_all for t in TOTALS)
    flag = '' if min_exp >= 5 else f'  [min_exp={min_exp:.2f}]'
    print(f"  {row['label']:45s}: "
          f"counts={row['counts']}  rates={row['rates']}  "
          f"chi2={row['chi2']:.2f}  p_raw={row['p']:.4f}  "
          f"p_Holm={hp:.4f}  {sig}{flag}")

# Pairwise Fisher exact for surviving features (thā/thī and ham)
print("\n--- Pairwise Fisher exact tests (significant grammatical features) ---")
SURVIVE_LABELS = ['Past-tense (thā/thī/the/thīñ)', 'Pronoun we (ham)']
for row in feat_data:
    if row['label'] not in SURVIVE_LABELS:
        continue
    print(f"  {row['label']}:")
    cnts = row['counts']
    pair_ps = []
    pair_info = []
    for ia, ib, (pa, pb) in [(0,1,('Ghalib','Faiz')),(0,2,('Ghalib','Faraz')),(1,2,('Faiz','Faraz'))]:
        table_2x2 = np.array([[cnts[ia], TOTALS[ia]-cnts[ia]],
                               [cnts[ib], TOTALS[ib]-cnts[ib]]])
        _, p_fe = stats.fisher_exact(table_2x2, alternative='two-sided')
        pair_ps.append(p_fe)
        pair_info.append((pa, pb, p_fe))
    # Holm on three pairwise
    ord_p = np.argsort(pair_ps)
    holm_pp = [0.0]*3
    prev = 0.0
    for rk, idx in enumerate(ord_p):
        cp = min(pair_ps[idx]*(3-rk), 1.0)
        holm_pp[idx] = max(cp, prev)
        prev = holm_pp[idx]
    for j, (pa, pb, p_raw) in enumerate(pair_info):
        hp2 = holm_pp[j]
        sig2 = '***' if hp2<0.001 else ('**' if hp2<0.01 else ('*' if hp2<0.05 else 'ns'))
        print(f"    {pa} vs {pb}: p_raw={p_raw:.4f}  p_Holm={hp2:.4f}  {sig2}")

# ── 13. Direct compound-token count ───────────────────────────────────────────

print("\n--- Compound tokens (hyphenated) per 1,000 words ---")
for poet in poet_names:
    n    = len(all_tokens[poet])
    comp = sum(1 for t in all_tokens[poet] if '-' in t)
    print(f"  {poet}: {comp} compound tokens  ({comp/n*1000:.1f} per 1k)")

# ── 14. Save CSVs ─────────────────────────────────────────────────────────────

# Poem-level stats with MATTR
with open(os.path.join(OUT,'poem_level_v3.csv'),'w',newline='',encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Poet','Poem_No','Tokens','TTR','MATTR','AWL','AWL_split',
                'Compound_rate','Hapax_ratio'])
    for poet in poet_names:
        for e in all_poems[poet]:
            m = e['metrics']
            w.writerow([poet,e['num'],m['n'],m['ttr'],m['mattr'],
                        m['awl'],m['awl_split'],m['compound_rate'],m['hrat']])

# Pairwise MW
with open(os.path.join(OUT,'pairwise_v3.csv'),'w',newline='',encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Metric','Pair','U','p_raw','p_Holm','Cliff_delta'])
    for k in metric_keys:
        for (a,b),U,rp,hp,d in mw_results[k]:
            w.writerow([k,f"{a} vs {b}",round(U,1),round(rp,4),round(hp,4),d])

# Grammatical features
with open(os.path.join(OUT,'gramm_features_v3.csv'),'w',newline='',encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Feature','Ghalib_n','Ghalib_1k','Faiz_n','Faiz_1k',
                'Faraz_n','Faraz_1k','chi2','p_raw','p_Holm'])
    for i, row in enumerate(feat_data):
        w.writerow([row['label'],
                    row['counts'][0],row['rates'][0],
                    row['counts'][1],row['rates'][1],
                    row['counts'][2],row['rates'][2],
                    round(row['chi2'],3),round(row['p'],4),round(holm_f[i],4)])

# Spearman correlations
with open(os.path.join(OUT,'spearman_length_v3.csv'),'w',newline='',encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Poet','Metric','Spearman_r','p'])
    for poet in poet_names:
        for metric,(r,p) in spearman_results[poet].items():
            w.writerow([poet,metric,r,p])

print(f"\n✓ CSVs saved to: {OUT}")

# ── 15. Updated boxplot with MATTR ────────────────────────────────────────────

matplotlib.rcParams.update({'font.family':'serif','font.size':10})

fig, axes = plt.subplots(1, 4, figsize=(16,5))
fig.suptitle('Poem-level Metric Distributions (n=14/15 per poet)',
             fontsize=12, fontweight='bold')

plot_keys = [
    ('ttr',  'Type-Token Ratio (TTR)'),
    ('mattr','MATTR (window=30)'),
    ('awl',  'Mean Token Length (chars)'),
    ('hrat', 'Hapax Legomena Ratio'),
]
labels_short = ['Ghalib','Faiz','A. Faraz']

for ax, (k, title) in zip(axes, plot_keys):
    vals = [data[p][k] for p in poet_names]
    bp   = ax.boxplot(vals, tick_labels=labels_short, patch_artist=True,
                      medianprops={'color':'black','linewidth':2})
    for patch, color in zip(bp['boxes'], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    H, p, eps2 = kw_results[k]
    sig = 'p<0.001' if p<0.001 else (f'p={p:.3f}' if p<0.05 else f'p={p:.2f}')
    ax.set_title(title, fontweight='bold', fontsize=9)
    ax.text(0.98,0.97,f'H={H:.2f}, {sig}\nε²={eps2:.2f}',
            transform=ax.transAxes,ha='right',va='top',fontsize=7.5,
            style='italic',
            bbox=dict(boxstyle='round,pad=0.2',facecolor='white',
                      edgecolor='grey',alpha=0.8))
    ax.tick_params(axis='x',labelsize=8)

plt.tight_layout()
fig.savefig(os.path.join(OUT,'fig5_boxplots_v3.png'),dpi=200,bbox_inches='tight')
print("Saved: fig5_boxplots_v3.png")

print("\n" + "="*62)
print("  v3 ANALYSIS COMPLETE  |  Outputs: " + OUT)
print("="*62)
