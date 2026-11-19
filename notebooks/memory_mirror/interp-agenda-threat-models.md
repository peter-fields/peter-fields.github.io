---
name: interp-agenda-threat-models
description: "The unifying frame for Peter's interp directions — all four audit a load-bearing structural assumption of scalable safety methods — plus per-direction threat model, theory of impact, and the objection to prepare for."
metadata: 
  node_type: memory
  type: project
  originSessionId: 1bf9c5be-cd24-473f-a263-4acde45df538
  modified: 2026-09-01T23:08:55.694Z
---

# Peter's interp agenda: threat models + theories of impact

**Origin (2026-09-01):** MATS feedback said his interp directions lacked an articulated **threat
model** and **theory of impact**. Resolution lists the same thing as a qualification — *"Can
credibly articulate why your area of alignment work is worth pursuing"* ([resolution-app.md]).
Worked out in conversation; **not yet written up as a standalone document** (offered, not yet
produced). His existing attempts: the ARENA Q6 CiS answer ([arena-app.md]) is the **generic**
understand→prevent chain and reads as unconsidered; the AIAF residual-geometry paragraph
([aiaf-fellowship-app.md]) is genuinely sharp and should be the template.

## 🔑 THE UNIFYING FRAME — the most valuable output of this session
Peter has been presenting four scattered directions. They are one agenda:

| Direction | The assumption it audits |
|---|---|
| Susceptibility / attention diagnostics | Are expensive causal interventions **necessary**? |
| Computation in superposition (CiS) | Is the feature **basis** right? |
| Residual stream geometry (W_QK = G + B) | Is the **metric** right? |
| Sloppy models in activation space | Is the **dimensionality** right? |

**"The field's scalable safety methods rest on unexamined structural assumptions, and I check
whether they hold."** That is a defensible research identity, it survives "why does this matter,"
and it is nearly verbatim Resolution's own stance (principled reasons for confidence vs. reactive
methods that don't tell you if or when they fail). **Use this as the spine of any research
statement.** It also answers "which box do I tick" — the agenda is foundations-of-deep-learning,
lives most naturally in **Learning Theory**, but should be flagged as spanning in the
other-areas field rather than picking one and hiding the rest.

## Per-direction

### Susceptibility / attention diagnostics
- **Threat model:** you cannot afford careful causal analysis of every model and deployment, so
  you need screens cheap enough to run everywhere.
- **Theory of impact:** forward-pass-only diagnostics that flag which components matter, without
  activation patching. Monitoring at scale. (The selling point of his own post is literally
  *"without requiring activation patching."*)
- Direct overlap with **Resolution's Learning Theory division, which uses susceptibilities to
  estimate model response to data-distribution perturbations** — same instrument, same stat-mech
  lineage. See [resolution-app.md].

### Computation in superposition
- **Threat model: false assurance from a wrong basis.** Sparse dictionaries are the field's main
  scalable interp tool and safety cases increasingly lean on feature enumeration. If Bhagat et al.
  are right that apparent-CiS is correlation exploitation over a much smaller effective variable
  set, the dictionaries decompose into the **wrong basis** — feature splitting and absorption are
  the visible symptoms. Enumerating pseudo-features while believing you've covered the model's
  computation is **worse than no interpretability, because it licenses deployment.**
- Sharpest form, from Peter's own note: **B compute modes may be invisible to SAE/CLT by
  construction** — structurally unseeable, not merely missed.
- **Theory of impact:** settle whether the atomistic assumption holds. Load-bearing either way.
- **⚠️ Objection to prepare:** a negative result is hard to run as a multi-year program. Needs an
  answer for what gets built if the assumption *does* hold.
- See [compressed-computation-project.md], [arena-app.md] Q6.

### Residual stream geometry (W_QK = G + B)
- **Threat model: safety monitors using a metric the model doesn't use.** Persona vectors,
  steering vectors, linear probes, activation-space monitors all measure similarity with the
  **Euclidean** inner product. The model never uses that inner product — it compares residual
  stream vectors through the bilinear forms in W_QK.
- **Concrete failure:** a monitor flags activations near a "deceptive" direction; something sits
  far in Euclidean distance but close in the model's own geometry and passes. A blind spot **by
  construction** — no threshold tuning fixes a wrong metric.
- **Theory of impact:** extract model-native geometry from the symmetric parts of W_QK across
  heads; test whether Euclidean and model-native neighborhoods diverge. If they do, every
  activation-space safety method needs re-basing; if not, a ubiquitous assumption gets validated.
- **⚠️ Objection to prepare — the first thing a theorist will ask:** W_QK is not a metric (G isn't
  positive definite, B is antisymmetric), so what does "close in the model's geometry" mean?
  Peter already flagged this himself in [astra-app.md]; he needs a real answer, not an
  acknowledgment.
- See [idea_qk_metric.md], [aiaf-fellowship-app.md], [idea_jlens_geometry.md].

### Sloppy models in activation space
- A theory of **low-dimensional structure**: most parameter directions don't matter, a few stiff
  ones control behavior.
- **Maps onto Resolution's "Personas" division** — described as *"theory and empirics of
  low-dimensional structure within model behavior."* Same claim, different vocabulary. Peter
  already pitched sloppy models to Rohan Hitchcock on the 7/30 call, so this is a **much stronger
  second-choice area than it looks**. See [resolution-app.md], [research_ideas.md].

## Downstream uses
Feeds: both Resolution essays (relevant-project + why-Resolution), the GI Lab pitch, the
NYU/Polymathic one-pager, and any future MATS/fellowship research statement. Write once, reuse.
