---
name: idea-identifiability-apd
description: "Research thread — attention parameterizations are non-identifiable (GL(d_head) gauge); APD/SPD decompose gauge-dependent objects. Target ICML 2027. Origin: Cheyne Weis EBM-attention paper, 2026-09-09."
metadata: 
  node_type: memory
  type: project
  originSessionId: becf5d22-ebb8-4190-9e91-ea4f756b8524
  modified: 2026-10-29T18:08:47.943Z
---

# Identifiability / gauge critique of parameter-space interp

**Why:** Peter's first ICML-shaped project. Emerged 2026-09-09 from reading **Cheyne Weis (UChicago physics) + Kyle Bojanek (Yale applied physics)**, *"Attention as an Energy-Based Model with local learning rules"* (draft dated 2026-09-05, in `~/Downloads/attention_local_learnin (1).pdf`). Both are thanked in the PRR paper acknowledgments — they're friends/colleagues, not strangers.

**How to apply:** Frame as **identifiability**, never *gauge*, for ML audiences — "gauge invariance" reads as physics jargon at ICML; "the decomposition is not identifiable" is the same claim in a word reviewers already respect. Keep gauge language for Cheyne/appendix.

## The core claim

For any attention head, pick invertible 64x64 M:
```
W_Q -> W_Q M        W_K -> W_K M^-T
```
The logit q·k is unchanged. So there is a **GL(d_head) = 4096-parameter redundancy** in how a head is written down. Consequences:
- Components of W_Q / W_K individually have **no invariant meaning**.
- **W_QK = W_Q W_K^T is the complete invariant content** of the QK circuit (verified by dimension count: 2·768·64 − 64² = 64·(768+768−64) exactly).
- Without extra structure, only **rank** survives the gauge — which is why APD's rank-based simplicity penalty is the crudest available invariant.
- APD/SPD decompose raw weight matrices ⇒ they decompose **non-identifiable objects**. Two runs can return gauge-equivalent solutions that look totally different, and the method can't tell.

## GATE EXPERIMENT — do this first (~1 week)

Run APD (**first verify whether SPD / Stochastic Parameter Decomposition superseded it in 2025** — the PDF is v4, Feb 2025) on an attention-bearing toy model across seeds. **Are different-seed solutions gauge-equivalent rather than genuinely different?**
- **Yes** → the 4096-dim flat direction is real, likely explains part of APD's documented hyperparameter sensitivity (their §4.2.2), and the paper writes itself.
- **No** → redundancy is theoretically real but empirically inert. No ICML paper. Retarget. Cost: one week, not a quarter.

## Paper shape (if the gate passes)

> Parameter-decomposition methods decompose weight matrices that are not identifiable. We characterize the attention redundancy exactly, show it induces flat directions that degrade decomposition stability, and decompose invariant combinations (W_QK, W_OV) instead — recovering ground-truth mechanisms more reliably on toy models.

Theory is essentially **already done** (worked out 2026-09-09). Needed: the gate, toy-model experiments with ground truth, GPT-2-scale as a section not the core.

## What APD actually says (arXiv 2501.14926v4, Apollo: Braun, Bushnaq, Heimersheim, Mendel, Sharkey)

- §4.2.4 **layer non-privileging** is their stated open problem: *"the rank of weight matrices cannot be defined without reference to the network layers."* **NOTE: the phi metric does NOT close this** — their problem is layer-*mixing* reparameterization; the QK gauge is within-head. Different problem, same family. Don't overclaim the fit.
- §4.2.2 documents heavy hyperparameter sensitivity — the hook for the flat-direction story.
- §3.2 is a **Toy Model of Compressed Computation** = the same territory as Peter's shelved [[compressed-computation-project]].
- **Sharkey** = the MATS mentor Peter wrote the W_QK=G+B proposal for; **Heimersheim** = intended audience for compressed computation. This lab already knows his name.

## Where Cheyne's phi comes in (the positive half)

Cheyne introduces a latent Gaussian phi_nu mediating x <-> phi <-> a, making learning Hebbian. The `(1/2)|phi|^2` term is an **inner product on the 64-dim head space** — it cuts the redundancy from GL(64) to O(64), so **singular values / lengths / angles become meaningful** where only rank was before. That's what upgrades a rank penalty to a spectrum penalty.
- Peter's sharpening (his own argument, 2026-09-09): the metric isn't an arbitrary add-on — the same term produces the correct marginal (Σ enters the softmax as `q^T Σ k`, so Σ=I *is* plain dot-product attention). Soft spot: Σ can be absorbed into weights, so it's canonical gauge-fixing, not derivation. It gets teeth only if phi is physically real, which is exactly Cheyne's §3-vs-§4 fork.
- **The negative half needs none of this** — the identifiability argument is plain linear algebra. Good for robustness; decide deliberately whether Cheyne/Kyle are coauthors or acknowledgments, and have that conversation early.

## Measured on GPT-2 small (2026-09-09, this session)

- **All 144 heads: sym(W_QK) has exactly 64 positive / 64 negative eigenvalues.** Forced by rank, not a GPT-2 quirk — sym(AB^T) with disjoint rank-64 column spaces inherits the hyperbolic inertia.
- Q/K subspace alignment (mean cos of 64 principal angles): **mean 0.407, range 0.265–0.906**; random-subspace baseline 0.289. `||B||_F/||G||_F`: mean 1.012, range 0.255–1.745.
- Most "energy-like": L0.H5 (cos .906, |B|/|G| .255), L0.H10, L0.H9. Least: L11.H10, L10.H7 — **at the random-subspace value**. Early = near-symmetric content matchers; late = pure directed routing.
- Induction head L5.H1 (induction score .918): keys built from **embedding only** collapse the induction target from attn .918 / rank 1 → attn .012 / rank 27. **K-composition = upstream heads write another head's kernel centers.** Both query and key pulls are ~37/41% `0_attn_out`, ~27/31% `0_mlp_out` — raw embedding doesn't crack the top 4 for either.

## Corrections logged (don't repeat these mistakes)

- **Cheyne's construction does NOT require symmetric W_QK.** His model is *conditional* — one query, context as external field. Symmetry is forced only in a *joint sequence-level* energy (the modern-Hopfield reading), which he never writes. Peter caught this.
- **Eq. 27 (`A = kappa I − W_Q^T W_Q`) is not a prediction about GPT-2.** His model is generative over x; GPT-2's residual stream comes from upstream layers. It's a normalizability check at most, and LayerNorm mostly dissolves even that.

## Prior art for the identifiability framing (logged 2026-10-07)

**Klindt, O'Neill, Reizinger, Maurer & Miolane**, "A unifying framework from neural superposition to sparse interpretable codes," *Nature Machine Intelligence* **8**, 1025–1037 (2026); preprint "From superposition to sparse codes" arXiv:2503.01824. **Cite the NMI version** — the arXiv v1 (Mar 2025) is retitled and likely revised.

Three-step perspective: (1) **identifiability theory** — nets trained to classify recover latents *up to a linear transformation* (their Thm 1 = Reizinger et al. 2024); (2) **compressed sensing / sparse coding** closes the residual linear freedom down to *permutation* under sparsity, needing M > O(K log(N/K)); (3) **permutation-invariant interpretability metrics** to evaluate.

**Why it matters here — it's a framing gift, not a scoop.** Same logical shape as this thread, one space over:
- The field *already accepts* "identifiable only up to a linear map" and has a closing story (sparsity) **in activation space**. Peter's move is that **parameter**-space decomposition (APD/SPD) has the identical problem and **no** closing story. Easier ICML sell: cite them for the frame, then point at the gap.
- Vindicates the "say identifiability, never gauge" decision — a whole Nature-journal perspective is built on that word.
- ⭐ **Best single steal — their §5.3 argument that an interpretability metric must be invariant to the residual symmetry** (they prove it for permutations: I(P g^-1) = I(g^-1)). Nobody does the parameter-space analogue: any quality/simplicity score on a weight decomposition must be invariant under GL(d_head), or it is scoring the coordinate choice. **This is the sharp, quotable asymmetry for the paper.** It also explains *why* rank is the only thing APD can legitimately penalize.
- **Their soft spot:** Thm 1 assumes dim(Z) = dim(Y) (M = N), which fails exactly in the superposition regime they care about — they flag it themselves in §5.1 Limitations. Don't lean on it harder than they do.
- Their **Def. 2** (h = f∘g linear AND non-orthogonal images of basis vectors) is a cleaner formal definition of superposition than Elhage's — use it.
- Open questions they list (non-Euclidean latent geometry, anisotropy) are adjacent to [[idea_qk_metric]]'s implicit metric.

**No information theory in it at all** — no IB, rate-distortion, MI or capacity. Does NOT belong in the IB/superposition bucket, and does **not** touch the Bauer-Bialek normative direction in [[research_ideas]], which stays unclaimed: this paper is purely recovery-oriented ("can we recover the features?"), never normative ("why is superposition optimal?").

**For [[compressed-computation-project]]:** their Fig. 4 uses the compressed-sensing bound M > O(K log(N/K)) to ask whether LLM widths permit recovery — a *recovery* criterion. Direction 4 is a *distortion-at-rate* criterion (reverse water-filling + participation ratio). Two capacity accountings of the same d << m setup that disagree about what N is: the PR argument says effective variable count is far below atomistic SAE counts, which would move their Fig. 4 dots. Blog-post-sized contrast.

**⚠️ NETWORKING — last author Nina Miolane directs the Geometric Intelligence Lab, UCSB** (ECE; NSF CAREER). That is the GI Lab in Peter's academic-route list that wanted a warm-intro vibe-check first — **this paper is the pretext**, and G+B / implicit-metric work is squarely "geometric signatures of artificial intelligence." Second author **Charles O'Neill** (ANU) is the O'Neill of the "SAEs fail optimal recovery, MLP encoders do better" result (O'Neill et al. 2025). Acknowledgments thank Alice Rigg, Josh Engels, Bruno Olshausen, Wieland Brendel — and **Sophia Sanborn** (cf. the dropped Stanford ENIGMA/Sanborn application).

## Prior art #2 — Park, Choe & Veitch, "The Linear Representation Hypothesis and the Geometry of LLMs" (arXiv 2311.03658, ICML 2024) — logged 2026-10-13

**The same GL(d) argument, made at the unembedding layer, and published at ICML.** Softmax P(y|x) ∝ exp(lambda(x)^T gamma(y)) is invariant under gamma -> A gamma + beta, lambda -> A^-T lambda. That is literally W_Q -> W_Q M, W_K -> W_K M^-T with lambda/gamma in place of q/k. They conclude the Euclidean inner product (cosine, projection) on the representation space is **not identified**, so they fix the metric with a criterion: a **causal inner product** = one in which causally separable concepts (can vary independently, e.g. male->female vs English->French) are orthogonal. Theorem: under it, the Riesz map sends each concept's unembedding representation (probe direction) to its embedding representation (steering vector). Closed-form choice: <g, g'>_C = g^T Cov(gamma)^-1 g' (whitening over the vocab; assumes the concept coordinates are uncorrelated, and picks a free D = I). Experiments: LLaMA-2-7B, 27 concepts (22 BATS 3.0 + 4 language pairs + 1 frequency).

**Use:** (a) the citation that makes the ICML pitch easy — reviewers already accepted "the bilinear form is identified only up to GL(d), so fix a metric with a principled criterion" for the readout; Peter's claim is the same thing per head, inside the network, where no one has done it. (b) Their Cov^-1 is a gauge fixing GL(d) -> O(d), the same move as Cheyne's phi. (c) Their limitation is his opening: the argument only works where a softmax bilinear form exists — the final layer. Every attention head is another such softmax, so the per-head version (G^h) is the natural extension. (d) Cheap experiment: compare G_crude (from [[idea_qk_metric]]) with Cov(W_U)^-1 on GPT-2 — do the internal metric and the causal metric agree? (e) Also the canonical citation for the J-lens critique ([[idea_jlens_geometry]]): raw residual-stream cosine is not meaningful.
Follow-up paper: Park, Choe, Jiang, Veitch, "The Geometry of Categorical and Hierarchical Concepts in LLMs" (ICLR 2025).

## ⚠️ 2026-10-29 corrections (from the Iliad AMI readings — detail in [[iliad-ami-feature-geometry]])
- **RoPE kills most of the QK redundancy**: the gauge M must commute with all RoPE rotations → per-plane rotation+scale only (d_head dims, not d_head²). OV keeps full GL(d_head). GPT-2 keeps full GL in QK.
- **VPD (Goodfire, May 2026; 67M RoPE model) is nearly gauge-covariant**: rank-1 components, QK read via the invariant pairing U_Q^T U_K. The non-invariant piece was APD's Schatten simplicity penalty. Redirect the gate experiment to OV / non-RoPE models.
- **Prior art for the embedding-layer version**: Karkada et al. (arXiv 2602.15029) App. B.2, gauge-fixed by gradient-flow balancedness. Training (weight decay, balancedness) already picks a gauge, so expect trained weights near the balanced representative.
- Residual stream itself is O(d) × scale in pre-norm models, so "cosine is not GL(d)-invariant" is the wrong objection there.

## Related

[[iliad-ami-feature-geometry]], [[idea_qk_metric]] (W_QK=G+B; the G_crude indefiniteness this could fix via PSD pullback metrics `sum_h W_Q W_Q^T + ...`), [[idea_jlens_geometry]] (same critique family, activation space — the J-space "mechanistically privileged" claim is metric-dependent because bare-direction composition needs a stream metric, unlike head-to-head), [[interp-agenda-threat-models]] (this is the *metric/basis* prong), [[compressed-computation-project]], [[mats-autumn-feedback]] (this thread is the theory-of-impact spine that feedback said was missing).
