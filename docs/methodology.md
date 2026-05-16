# Methodology

> Companion document to `paper.md`. This file contains the full *narrative*
> methodology — threat model, related work, design rationale, experiment
> design, ethics, and reproducibility — and is intended to survive
> regeneration (unlike `paper.md`, which is rewritten by
> `generate_report.py`).

---

## Abstract

We address **delayed-activation supply-chain malware** in PyPI — malicious packages whose harmful behaviour activates after installation, often via staged payloads, environment triggers, or time-based gating. Existing defences emphasise *install-time* and *static* signals and are, by construction, blind to this threat class. We build a unified, reproducible, M1-Pro-runnable evaluation framework that (i) explicitly separates the *install phase* from the *post-install phase* of runtime behavioural telemetry, (ii) compares 8 models — classical, recurrent, attention-based, Transformer, graph-attention over runtime provenance, and a masked-event self-supervised encoder — across 3 seeds and 3 temporal views, (iii) runs ablations on temporal view, feature group, and sequence length, (iv) evaluates drift under chronological splits and robustness under a 5-axis non-weaponised adversarial battery, and (v) reports paired statistical tests with Bonferroni correction. The framework is designed for overnight unattended execution on Apple Silicon, is resume-safe, and auto-populates a research artefact summary on completion.

---

## 1. Introduction

The PyPI ecosystem is a high-value target for supply-chain attackers. Incidents over the past several years show a clear shift from naively malicious packages (which install-time and static analyses catch easily) towards packages that behave benignly during installation and trigger malicious behaviour only afterwards — minutes, hours, or days later — often only when specific environmental conditions are met. This *delayed-activation* class subsumes staged payloads, dependency-confusion exfiltration, dormant backdoors, and low-and-slow data theft.

A defender restricted to install-time analysis is, by construction, blind to this entire class. Static analysis cannot distinguish "imports `os` and calls `subprocess`" (legitimate) from "imports `os`, calls `subprocess`, but only after a 24-hour timer and only if `$AWS_PROFILE` is set" (malicious) without executing the code. Even *install-time* dynamic analysis cannot, because the trigger fires later.

The contribution of this paper is therefore *coverage-additive* before it is *accuracy-additive*: we extend defensive visibility into a phase of the threat lifecycle (post-install behaviour) that current PyPI defences largely ignore.

---

## 2. Threat Model

### 2.1 Attacker goals
1. Achieve code execution on hosts that install a controlled PyPI package.
2. Persist long enough to exfiltrate data or stage further payloads.
3. Evade install-time and static defences.

### 2.2 Attacker capabilities
- Full control over the package's source, metadata, dependencies, and install hooks.
- Ability to embed staged-payload retrieval, time/environment-based triggers, and obfuscation.
- Ability to randomise, fragment, or temporally delay malicious syscalls.
- Knowledge that defenders may run packages in sandboxes; the attacker may attempt sandbox detection or extend dwell time to outlast sandbox observation windows.

### 2.3 Attacker constraints
- The attacker cannot tamper with the defender's telemetry-collection probe (we explicitly mark this as a limitation in §11; eBPF probes themselves are kernel-side and harder to subvert from a Python package).
- The attacker pays a behavioural cost for each evasion strategy: delayed-shift extends time-to-payload (reducing campaign throughput); fragmentation increases sequence length (creating more observation opportunities); randomisation makes provenance graphs *more* distinctive in some dimensions.

### 2.4 Defender visibility assumptions
The defender observes, over a controlled execution environment with an *install phase* and a *post-install phase*:
- process ancestry / lineage,
- syscall events (the canonical eBPF surface),
- filesystem operations (creates, writes, deletes; hidden/dotfile/temp/home/etc paths),
- network operations (outbound connection counts, unique remote hosts, DNS lookups, non-PyPI destinations),
- dependency-graph signals (depth, breadth, dynamic/obfuscated imports),
- delayed-activation indicators (sleep-call counts, time-to-first-network, time-to-first-exec, dormant seconds, post-install burst flag),
- static-but-cheap signals (package size, file counts, setup.py eval/exec counts, package age).

### 2.5 Trust boundaries
- Telemetry-collection probe → **trusted**.
- Package code → **untrusted**.
- Dataset labels → trusted at the granularity of the published benchmark.
- Defender's ML inference → trusted.

### 2.6 What this threat model excludes
- Attacks against the telemetry probe itself.
- Attacks that rely entirely on hardware side-channels (cache, power).
- Attacks on the defender's ML model via adversarial inputs at *deployment* time (we evaluate evasion at *evaluation* time only).
- Insider attacks on the defender's labelling pipeline.

These exclusions are explicit limitations in §11 and inputs to future work.

---

## 3. Research Questions

| RQ | Statement |
| --- | --- |
| RQ1 | Can delayed behavioural telemetry outperform install-time-only analysis for zero-day malware detection? |
| RQ2 | Which temporal behavioural patterns are most predictive of malicious intent? |
| RQ3 | How robust are sequence-aware models against delayed-activation evasion strategies? |
| RQ4 | How does behavioural drift affect detection performance over time? |
| RQ5 | What trade-offs exist between detection latency and detection accuracy? |
| RQ6 | Can graph-based provenance modelling improve runtime behavioural attribution? |
| RQ7 | How effective is self-supervised behavioural pretraining for supply-chain malware detection? |
| RQ8 | Which telemetry modalities contribute most strongly to explainable detection? |
| RQ9 | How much operational overhead does the proposed system add in realistic enterprise settings? |
| RQ10 | Which features remain stable under adversarial behavioural adaptation? |

Each RQ maps to a concrete experiment artefact under `results/` (see `README.md`).

---

## 4. Related Work (rationale, not citations)

We position this work against three lines of research and explicitly motivate why each is *insufficient*:

1. **Static-analysis defences (e.g. metadata-based typosquat detectors, AST scanners).** Cannot observe runtime behaviour; blind to staged payloads by construction.
2. **Install-time dynamic analysis (e.g. DySec-family systems and the QUT-DV-series benchmarks).** Observes behaviour, but only during installation. Misses the entire post-install phase. *Our framework's headline ablation directly measures this gap.*
3. **OWASP-style supply-chain risk inventories.** Useful for organising threats but do not constitute detection systems.

The relevant *baseline conceptual systems* are the eDySec / DySec line of work for dynamic install-time analysis and the QUT-DV-series benchmarks for evaluation. We deliberately do not cite specific papers in this auto-generated document; the manuscript-writer prompt (`paper_writer_prompt.txt`) instructs the LLM author to fill in concrete citations rather than fabricate them.

---

## 5. Why eBPF, in five sentences

eBPF lets the defender collect kernel-level telemetry (syscalls, process exec/fork, network 4-tuples, file operations) with overhead measured in single-digit-percent CPU on production workloads. It is harder to evade from inside a Python package than user-space hooks, because it observes the kernel-side syscall boundary. It naturally captures process ancestry, which is the substrate of runtime provenance graphs. It scales to enterprise deployment without LD_PRELOAD games or container-runtime modifications. In this artefact we use *eBPF-style semantics* (the same event-level signals an eBPF probe would emit) without requiring an actual Linux probe, so the framework runs on M1 macOS; a Linux eBPF deployment is the natural next step.

---

## 6. Delayed Behavioural Fingerprinting (the core idea)

A *behavioural fingerprint* in this work is the joint distribution over `(syscall token, position, phase, surrounding-context)` exhibited by a package's runtime telemetry. A *delayed* fingerprint is one whose discriminative mass concentrates in the post-install phase. Three design choices follow:

1. **Explicit phase labelling.** Every event in every sample carries a 0/1 phase flag (install vs post-install). Models can therefore *attend* to phase rather than infer it from position.
2. **Phase-conditional ablation.** We do not merely report aggregated metrics; we re-train models on each phase in isolation and compare. This is the only way to *quantify* the post-install contribution.
3. **Phase-aware adversarial transforms.** Our `delayed_shift` transform pushes dangerous tokens from the install phase into the post-install phase; `low_and_slow` sparsifies them. This isolates which evasions are made cheaper or more expensive by phase awareness.

---

## 7. Temporal Sequence Modelling

Models M4 (GRU), M5 (Attention-GRU), and M6 (Transformer) all operate on the per-step event stream `(syscall_token, phase, per-step features)`. Each event is embedded as `[token_emb || phase_emb || event_feat]`. The recurrent models pool via the last hidden state (M4) or additive attention over the bidirectional hidden states (M5). The Transformer prepends a learned CLS token and uses pre-norm self-attention with learned positional embeddings, pooling from the CLS position.

The Transformer is intentionally the *structural twin* of the self-supervised encoder (M8) so the head-to-head comparison in §9 isolates the SSL contribution.

---

## 8. Graph-Based Modelling

M7 is a 2-layer, 4-head Graph Attention Network operating on per-sample syscall-transition provenance graphs:

- **Nodes:** distinct syscall tokens that appear in the sample.
- **Edges:** temporal transitions `tok_t → tok_{t+1}` (deduplicated; self-loops removed; self-contribution preserved via the layer's residual).
- **Node features:** `(count_norm, mean_phase, first_seen_norm, last_seen_norm)` — 4-dimensional, simple by design.

We implement the GAT layer *from scratch* in PyTorch with vectorised `index_add_` attention aggregation, so the project installs cleanly on macOS without `torch-geometric` or `dgl`. The implementation is in `models.py: GATLayer / GraphAttentionClassifier`.

**Why graph context.** Sequence models are sensitive to event ordering; graph models are sensitive to event *adjacency*. These are different inductive biases. The `randomize_order` adversarial transform deliberately exploits the sequence bias to test whether the graph bias is more robust to it.

---

## 9. Self-Supervised Behavioural Pretraining

M8 implements masked-event modelling:
1. 15% of non-padding event tokens are replaced with a `[MASK]` token.
2. The same Transformer backbone as M6 processes the masked sequence.
3. A linear head predicts the original tokens at masked positions.
4. After pretraining, the same backbone is fine-tuned with a classification head on labelled data.

The pretraining and fine-tuning epoch counts (and the budget split: 40% pretraining / 60% fine-tuning of the per-experiment time budget) are configured in `config.yaml`. The structural identity between M8 and M6 is the experimental control: any F1 gap is attributable to the SSL objective, not to architecture.

**Why SSL.** Labels in malware telemetry are expensive and biased (we only label what we already detected); unlabelled telemetry is abundant. SSL exploits this asymmetry. We also expect SSL representations to be more drift-tolerant because they are shaped by *what events typically follow what events*, independently of labels.

---

## 10. Experiment Design

### 10.1 Splits
- **Random stratified split:** 70 % / 15 % / 15 % (train / val / test).
- **Chronological split:** train on the earliest 70 %, val on the next 15 %, test on the latest 15 %. Used for drift evaluation.

### 10.2 Seeds
Three seeds (`13`, `29`, `47`) per condition. All randomness is centralised via `utils.set_global_seed`.

### 10.3 Ablation axes
| Axis | Levels |
| --- | --- |
| Temporal view | full / install-only / post-install-only |
| Feature group drop | none / syscall / filesystem / network / dependency_graph / delayed_indicators / static |
| Sequence-length truncation | 16 / 32 / 64 / 128 |
| Model family | LR / RF / MLP / GRU / Attn-GRU / Transformer / GAT / SSL-encoder |
| Adversarial transform (test-time, mal-only) | clean / delayed_shift / randomize_order / fragment / noise_inject / low_and_slow |

### 10.4 Training defaults
AdamW; cosine annealing; learning rate 1e-3; weight decay 1e-4; gradient clipping 1.0; early stopping with patience 6; per-experiment time budget 25 min; batch size 64 with adaptive halving down to 8 on OOM.

### 10.5 Resume semantics
Every torch epoch writes a checkpoint atomically. Every completion writes the result to `results/{key}.json` and updates `results/experiment_state.json`. Rerunning the launcher skips completed `(view, model, seed)` triples.

---

## 11. Metrics

We report *all* of: accuracy, precision, recall, F1, macro F1, weighted F1, balanced accuracy, MCC, ROC-AUC, PR-AUC, FPR, FNR, plus operational metrics: inference latency, throughput, training wall time, peak memory. Confusion matrices, ROC curves, and PR curves are saved per experiment for visual inspection.

### Metric choice rationale
- **F1 / MCC** are the headline metrics because the dataset is class-imbalanced and threshold-sensitive.
- **ROC-AUC + PR-AUC** are reported together because PR-AUC is more informative under class imbalance.
- **FPR + FNR** are reported separately because deployers care about both directions and a single F1 hides their balance.
- **Inference latency / throughput** are first-class metrics (not afterthoughts) because the system is *only* useful at scan-time scale.

---

## 12. Statistical Testing

For every pre-registered comparison we report:
- mean Δ across seeds,
- paired *t*-test on per-seed values,
- Wilcoxon signed-rank test (non-parametric robustness check),
- Cohen's *d* effect size,
- Bonferroni-corrected *p*-value across the comparison family.

We are *explicit* that `n = 3` seeds yields wide confidence intervals and limited statistical power. The Bonferroni correction is reported for transparency, not to inflate significance claims. The pre-registered comparison family (see `generate_report.py: compute_significance`) is fixed *before* training begins, which constrains the multiple-comparison surface.

---

## 13. Drift Analysis

For drift we:
1. Sort samples chronologically by timestamp.
2. Train the Transformer on the earliest 70 %, validate on the next 15 %.
3. Partition the latest 15 % into 5 equal-time-quantile rolling windows.
4. Evaluate F1 in each window without retraining.
5. Plot the F1 trajectory.

The slope of that trajectory is operationally the *retraining-cadence signal* a deployer should respect.

---

## 14. Adversarial Evaluation

Five non-weaponised, telemetry-level transforms are applied to malicious test samples (only):

| Transform | What it does at the telemetry layer |
| --- | --- |
| `delayed_shift` | swaps dangerous-token positions later in the sequence (simulates timer/staged payload) |
| `randomize_order` | randomly permutes all event positions (simulates syscall-order shuffling) |
| `fragment` | inserts no-op gaps every ~8 events (simulates fragmented execution) |
| `noise_inject` | replaces ~5 % of events with benign tokens (simulates cover traffic) |
| `low_and_slow` | drops 2/3 of dangerous tokens (simulates dormant execution) |

We emphasise that these are **transforms on observed telemetry**, not generators of malicious code. Their purpose is to *bound* defender robustness under realistic evasion budgets, not to simulate a complete attacker.

---

## 15. Explainability

Three independent explanations are produced:
1. **Random Forest impurity importances** on the full flat feature set (top-20).
2. **SHAP TreeExplainer mean |value|** on a 200-sample subset (top-20).
3. **Attention heatmaps** for the attention-GRU, showing which event positions the model concentrates on.

We do *not* claim that any of these is the "right" explanation; we report all three and let the concordance / discordance speak for itself.

---

## 16. Limitations

See `README.md` for the deployer-facing version. The methodological version:

1. *n* = 3 seeds. Wide confidence intervals; we mitigate via paired tests and Bonferroni correction, but acknowledge limited power.
2. Provenance graphs are derived from sequences, not from a live eBPF probe. Production deployment requires the latter.
3. Adversarial transforms are telemetry-level and do not model an attacker who can also evade the data-collection probe.
4. Single dataset (QUT-DV25). Cross-dataset generalisation untested.
5. MPS is a fast-moving backend; some operations have CPU-fallback paths and AMP is disabled.
6. We do not evaluate against an *adaptive* adversary that optimises evasion against the trained detector — only against a fixed adversarial battery.

---

## 17. Ethics

This work is defensive. We do not release exploit code, malware samples, or weaponised payloads. The adversarial transforms operate exclusively on telemetry; they do not generate or simulate malicious code. The dataset is a public benchmark; no individuals' data are processed. The framework is designed to inform defenders, not to assist attackers.

We have considered the dual-use risks. The released artefact accelerates *defenders* (it provides a reproducible evaluation harness for delayed-activation detection) but does not provide novel offensive capability — the evasion *concepts* covered by the adversarial battery (delayed activation, randomisation, fragmentation, low-and-slow, noise injection) are already well known in the threat-modelling literature, and the implementation operates only on telemetry tensors.

---

## 18. Reproducibility

Every reported number derives from:
- a fixed `config.yaml` snapshot stored under `results/`,
- 3 deterministic seeds,
- a single launcher script,
- a single aggregator script,
- a deterministic placeholder-fill step into `paper.md`.

A clean checkout, a QUT-DV25 drop into `data/qut-dv25/`, and `bash run_all.sh` produces, in 8–12 hours on M1 Pro, the full `results/`, `figures/`, and populated `paper.md`. Running `generate_report.py` again on the same `results/` produces byte-identical aggregate outputs (modulo regeneration timestamps).

---

## 19. Future Work

(Mirrored in `paper.md §18`; the deployer-facing version.)

1. **eBPF-native deployment** on Linux installation hosts.
2. **Adaptive adversaries** — attacker evasion policies optimised against the detector under a fixed budget.
3. **Co-evolutionary detection** — iterative attacker/defender training with explicit arms-race tracking.
4. **Online / streaming detection** with per-event decision emission and detection-delay scoring.
5. **Federated detection** with differential-privacy or secure-aggregation across multiple enterprises.

All five are designed-for by the current framework's model and data interfaces.