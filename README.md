# Urdu Poetry Stylometry

Replication materials for:

> Fayaz Ali Shah. "Lexical Variation in the Urdu Ghazal: A Computational Stylometric Comparison of Ghalib, Faiz, and Ahmad Faraz." Department of Linguistics, [University Name].

---

## Repository Contents

| File | Description |
|------|-------------|
| `analyse_v3.py` | Main analysis script: poem-level metrics, KW tests, pairwise MW + Holm, Cliff's delta, Fisher exact, Spearman correlations, equal-token subsampling, grammatical features |
| `corpus_appendix.csv` | Opening lines, token counts, and sequential IDs for all 44 ghazals |
| `poem_level_v3.csv` | Per-poem values: TTR, MATTR, AWL, compound rate, hapax ratio |
| `pairwise_v3.csv` | Pairwise Mann-Whitney U, Holm-corrected p, Cliff's delta for all metrics |
| `gramm_features_v3.csv` | Grammatical feature counts, rates per 1k, chi-square, Holm-corrected p |
| `spearman_length_v3.csv` | Spearman r between poem length and each metric, within each poet |
| `mattr_sensitivity.csv` | MATTR Kruskal-Wallis results at window sizes 20, 30, and 50 |
| `main.tex` | LaTeX source (requires LuaLaTeX + Times New Roman) |
| `refs.bib` | BibTeX references |
| `main.pdf` | Compiled paper (8 pages) |

**Poem texts are not included.** All 44 ghazals are freely accessible at [Rekhta.org](https://www.rekhta.org) in Roman Urdu transliteration. `corpus_appendix.csv` provides opening lines and sequential IDs to locate each poem.

---

## How to Replicate

### Requirements

- Python 3.12+
- `numpy` 2.4.6
- `scipy` 1.17.1
- `matplotlib` 3.10.9

```bash
pip install numpy scipy matplotlib
```

### Directory structure expected by the script

```
project/
  data/
    ghalib/ghalib_poems.txt
    faiz/faiz_poems.txt
    ahmad_faraz/ahmad_faraz_poems.txt
  scripts/analyse_v3.py
  output/          (created automatically)
```

Each `.txt` file contains Roman Urdu transliterations with numerical boundary markers (lines matching `^\d+\.?\s*$` after stripping) separating individual poems.

### Run

```bash
python scripts/analyse_v3.py
```

All statistics are printed to stdout and saved to `output/`.

### Random seed

`random.seed(42)` and `numpy.random.seed(42)` are set before the equal-token subsampling step. All other procedures are deterministic.

---

## Corpus Notes

- **Ghalib**: 14 poems (source file markers 1, 2, 4–15; marker 3 absent from the Rekhta download). Sequential analysis IDs G1–G14.
- **Faiz Ahmad Faiz**: 15 poems (F1–F15).
- **Ahmad Faraz**: 15 poems (Fa1–Fa15).
- **Total**: 44 poems, 5,018 tokens after preprocessing.
- Single-character tokens are removed globally (101 tokens, <2% of corpus). The largest category is `e` (43 occurrences, the izafat connective in some transliteration schemes).

---

## Key Results

| Metric | KW H | p | epsilon-squared |
|--------|------|---|-----------------|
| TTR | 3.89 | 0.143 ns | 0.046 |
| MATTR (window=30) | 1.26 | 0.532 ns | 0.000 |
| Mean token length | 16.30 | 0.0003 *** | 0.349 |
| Compound rate (per 1k) | 16.68 | 0.0002 *** | 0.358 |
| Hapax ratio | 13.76 | 0.001 ** | 0.287 |

epsilon-squared formula: max(0, (H - k + 1) / (N - k)), k = 3, N = 44.

---

## Citation

```
Shah, F. A. (2025/2026). Lexical Variation in the Urdu Ghazal: A Computational
Stylometric Comparison of Ghalib, Faiz, and Ahmad Faraz. [Journal Name].
```

---

## License

Code: MIT License. Poem texts are the property of their respective rights holders; access via Rekhta.org.
