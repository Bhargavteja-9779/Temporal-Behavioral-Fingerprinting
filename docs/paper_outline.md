# Paper Outline — Q1 Journal Submission

> Section-by-section outline for the manuscript. Each section is mapped
> to (a) the artefact subdirectory it draws on, (b) the figure(s) /
> table(s) to include, and (c) the key claim it must support. Use this
> together with `paper_writer_prompt.txt` and `paper.md`.

---

## Target venues (in priority order)

1. **IEEE Transactions on Information Forensics and Security (TIFS)** — best fit (defensive systems + statistical rigour).
2. **Elsevier Journal of Information Security and Applications (JISA)** — good fit (applied security ML).
3. **Computers & Security** — good fit (broad defensive scope).
4. **IEEE Access** — fastest path; broad scope; lower selectivity.
5. **ACM Transactions on Privacy and Security (TOPS)** — possible if the threat model is elevated to first-class contribution.

---

## Structure (≈12 pages, two-column)

### Abstract (≈250 words)
- Problem: delayed-activation supply-chain malware in PyPI.
- Limitation of prior work: install-time and static-only defences are coverage-blind to this class.
- Contribution: unified harness, 8 models, 3 seeds, 3 temporal views, statistical testing, drift + adversarial evaluation, fully reproducible.
- Headline result: Δ(full − install-only) F1 = {{DELTA_FULL_VS_INSTALL_F1}}, paired p = {{SIG_FULL_VS_INSTALL_P_BONF}}.
- Artefact + reproducibility statement.

### 1. Introduction (1 page)
- Open with the *coverage* argument, not the *accuracy* argument: install-time defences are blind to a threat class, not merely weak on it.
- Motivating example: staged-payload malware.
- Contribution list (5 bullets, mirror `paper.md §1`).
- Roadmap.
**Draws on:** `paper.md §1`, `methodology.md §1`.

### 2. Threat Model (0.75 pages)
- Attacker goals / capabilities / constraints.
- Defender visibility assumptions.
- What this threat model excludes (be honest — this protects the paper from referees).
**Draws on:** `methodology.md §2`. **Inline figure suggestion:** a small diagram of trust boundaries.

### 3. Related Work (0.75 pages)
- Static analysis line (insufficient: no runtime visibility).
- Install-time dynamic analysis line (eDySec / DySec / QUT-DV-series) — *insufficient because it misses post-install*, which is the gap we measure.
- OWASP-style risk inventories (organising, not detection).
- Note explicitly to the LLM author: *fill in citations; do not fabricate*.
**Draws on:** `methodology.md §4`.

### 4. Methodology (3 pages)
- §4.1 Behavioural data and feature engineering — `paper.md §3`, `methodology.md §6`.
- §4.2 Models (M1–M8), with the structural-twin point about M6 and M8.
- §4.3 Temporal views (full / install-only / post-install-only) — the headline ablation.
- §4.4 Graph construction (provenance graphs from event streams).
- §4.5 Self-supervised pretraining objective (masked-event modelling).
**Draws on:** `methodology.md §6–§9`, `models.py`.
**Inline figure suggestion:** the eight-model summary table.

### 5. Experiment Design (1 page)
- Splits (random + chronological).
- Seeds, ablation axes, training defaults.
- Statistical tests and Bonferroni correction.
- Adversarial battery (with the explicit *non-weaponised* framing).
**Draws on:** `methodology.md §10–§14`.

### 6. Results (3 pages)
- **Table 1: main results, per-model on the full view.** From `results/latex_main_table.tex`.
- **Figure 1: model comparison heatmap.** From `figures/model_comparison_heatmap.png`.
- **Figure 2: temporal-view ablation.** Bar chart of F1 under {full, install-only, post-install-only} for the Transformer.
- **§6.1 Headline ablation.** Report Δ, *t*-test, Wilcoxon, Cohen's *d*, Bonferroni *p*. From `paper.md §14`.
- **§6.2 Sequence-length sensitivity.** Figure 3: `figures/truncation_f1.png`.
- **§6.3 Drift.** Figure 4: `figures/drift_transformer_f1.png`. Interpret the slope as retraining-cadence signal.
- **§6.4 Adversarial robustness.** Figure 5: `figures/adversarial_f1.png`. Discuss which evasions are cheapest for the attacker.
- **§6.5 Self-supervised vs supervised-only.** Side-by-side comparison of M6 vs M8.
- **§6.6 Graph vs sequence.** Side-by-side comparison of M6 vs M7.
- **§6.7 Feature importance.** Figure 6: top-20 from Random Forest, top-20 from SHAP, concordance discussion.

### 7. Discussion (1 page)
- The coverage-additive vs accuracy-additive framing (the paper's strongest qualitative claim).
- Where the GAT shines (ordering-invariant evasions) and where it does not (small-graph samples).
- Where SSL shines (drift) and where it does not (clean test).
- The retraining-cadence implication of the drift slope.
**Draws on:** `paper.md §15`.

### 8. Limitations (0.5 pages)
- *n* = 3 seeds.
- Sequence-derived provenance graphs vs live eBPF.
- Telemetry-level adversarial transforms vs a true adaptive adversary.
- Single dataset.
- MPS-specific operational caveats.
**Draws on:** `methodology.md §16`.

### 9. Ethics (0.25 pages)
- Defensive only; no exploit code; no malware samples; no weaponised payloads.
- Dual-use considered; the evasion *concepts* are already public; the implementation is telemetry-only.
**Draws on:** `methodology.md §17`.

### 10. Reproducibility (0.25 pages)
- One launcher, deterministic seeding, real-data-first loader, resume-safe state, auto-populated `paper.md`.
- Code + config + figures + populated paper artefact released.
**Draws on:** `methodology.md §18`.

### 11. Conclusion (0.25 pages)
- Restate the coverage claim.
- Restate the headline numbers.
- Future work (3 bullets max).

### References
- LLM author to populate. *Do not fabricate.* Use general-area citations (DySec / eDySec / QUT-DV-series, OWASP supply-chain risks, graph attention networks, masked-language-modelling for sequences, eBPF for runtime telemetry).

### Appendix A: Full per-model / per-view results
- The full `aggregate_summary.csv` rendered as a table.

### Appendix B: Reviewer Anticipation
- Pre-emptively identify the three weakest points and prepare responses:
  1. **"n = 3 seeds is too small for the statistical claims."** Response: we report both raw and Bonferroni-corrected *p*-values and Cohen's *d*; the pre-registered comparison family is fixed; we explicitly call this out as a limitation in §8.
  2. **"Sequence-derived provenance graphs are not eBPF."** Response: acknowledged; we use eBPF-style *semantics*; production deployment on Linux is future work. The methodological contribution is the harness, not the probe.
  3. **"The adversarial transforms are simplistic."** Response: acknowledged; they are *bounds*, not exact measurements. Adaptive adversarial evaluation is future work. The contribution of the current battery is reproducibility, not adversarial completeness.

---

## Figure / table inventory (with file paths)

| Asset | File |
| --- | --- |
| Table 1 (main results) | `results/latex_main_table.tex` |
| Figure 1 (model heatmap) | `figures/model_comparison_heatmap.png` |
| Figure 2 (temporal-view ablation bars) | `figures/model_f1_bars.png` |
| Figure 3 (truncation sensitivity) | `figures/truncation_f1.png` |
| Figure 4 (drift trajectory) | `figures/drift_transformer_f1.png` |
| Figure 5 (adversarial robustness) | `figures/adversarial_f1.png` |
| Figure 6 (feature importance) | `figures/feature_importance_rf.png` + `figures/shap_importance.png` |
| Figure 7 (significance panel) | `figures/significance_panel.png` |

---

## Page-budget sanity check

| Section | Target pages |
| --- | --- |
| Abstract + Intro | 1.25 |
| Threat Model | 0.75 |
| Related Work | 0.75 |
| Methodology | 3.00 |
| Experiment Design | 1.00 |
| Results | 3.00 |
| Discussion | 1.00 |
| Limitations | 0.50 |
| Ethics | 0.25 |
| Reproducibility | 0.25 |
| Conclusion | 0.25 |
| **Total** | **12.00** |

References and appendices spill into the back matter and do not count against the page budget for most target venues.