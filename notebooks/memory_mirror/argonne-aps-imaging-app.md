---
name: argonne-aps-imaging-app
description: "Argonne APS postdoc — learning-enabled X-ray imaging (Computational Science & AI Group, X-ray Science Division): tailored resume built 2026-08-26; the BETTER of the two Argonne fits. Submitted 2026-09-01 — no response as of 2026-10-21 (presumed dead)."
metadata: 
  node_type: memory
  type: project
  originSessionId: 1bf9c5be-cd24-473f-a263-4acde45df538
  modified: 2026-10-21T19:02:11.651Z
---

# Argonne APS — Postdoctoral Appointee, learning-enabled imaging

Computational Science and Artificial Intelligence Group, **X-ray Science Division**, Advanced
Photon Source. Lemont, IL. $72,879–$121,465. Same pay band and job profile as the Forge role
([argonne-forge-app.md]) but a **different division** — applying to both is fine and
unremarkable; just don't send near-identical letters.

**Peter's call 2026-08-26: apply to this one FIRST.** Agreed with CC's read that it's the
better fit.

## STATUS — 🚀 **SUBMITTED 2026-09-01.** Awaiting response; no action unless they reply.
Resume + cover letter both finalized after several review passes. **Salutation: "Dear Dr.
Cherukara"** — Mathew Cherukara leads the CAI group (confirmed via search; anl.gov 403s to
automated fetch, Peter verified on the site). His stated personal research includes **AI-guided
autonomous experiments**, which is exactly the posting's adaptive-acquisition bullet — the letter
leans on that thread. Upload also needs the **diploma** (Peter has it).

**Cover letter:** Peter wrote it himself over 3 drafts from CC's outline
(`Fields_Peter_CoverLetter_argonne_aps_OUTLINE.docx`). Final structure: physics-informed ML on
noisy biological data → interdisciplinary work → ICML paper (temperature-tuning theoretical
grounding) → gaps named honestly + "the underlying mathematics is not new territory" bridge →
adaptive acquisition as information-theoretic experimental design → Chicago/Lemont, available
early November. **He chose protein EBMs over kinetic Ising as the lead example** — correctly:
fitting Potts models to sequence alignments *is* the inverse Ising/Potts problem, and it has the
publication record behind it (kinetic Ising was only a talk). See tailoring notes below.

**Tailored resume:** `notebooks/other_jobs/Fields_Peter_Resume_argonne_aps.docx` (CC's draft;
Peter's shipping copy is reformatted in his own visual template and is the authoritative one).

Project context: soil microbial communities imaged at the upgraded APS synchrotron,
nanometer-to-micron resolution. Work spans 3D reconstruction of noisy/heterogeneous datasets,
**real-time adaptive acquisition** guiding beamline measurements, and multimodal fusion of
structural/chemical/biological signals.

## Why this beats Forge for Peter
- **Physics is a named degree**, not a "related field" afterthought (Forge listed CS/biomed
  informatics/comp bio first).
- Their preferred qual **"inverse problems or physics-informed machine learning"** is literally
  his dissertation. The **kinetic Ising non-reciprocal connection inference** work is an inverse
  problem in the strict sense — recovering coupling structure from observed dynamics.
- **The gap is a better gap.** Forge's hole (federated learning) is a *systems* gap — you have
  built the infrastructure or you haven't. This role's hole (computational imaging/tomography)
  is a *domain* gap sitting on math he already owns: ill-posed inverse problems, regularization,
  priors, inference from noisy undersampled data.
- **"Adaptive acquisition strategies … in real time" = information-theoretic experimental
  design.** Palmer group is an information-in-biological-systems lab. Genuine thread, worth
  raising in an interview/letter — reads as insight rather than keyword matching.

**Real gaps:** no synchrotron/tomography experience, no computer vision, soil microbiology is a
new domain. He clears the required bullet on ML alone ("machine learning, computational imaging,
computer vision, *or* signal processing").

## Tailoring decisions (differ from the Forge version)
- Title → "Computational Physicist | Machine Learning Researcher | Inverse Problems &
  Physics-Informed Modeling". Physics identity **emphasized**, not softened.
- **Julia restored to "primary language" and listed first** — for this role scientific computing
  is a strength, unlike Forge where the req was Python-specific. Opposite call from
  [argonne-forge-app.md] on purpose.
- Kinetic Ising work promoted to the **first** experience bullet and the **first** talk.
- ⚠️ **Messinger/CCNY experimental work and the battery angle: TRIED AND REVERSED (2026-08-31).**
  CC restored the Messinger entry (impedance spectroscopy, instrument-facing) as a beamline
  adjacency, and twice pitched the battery paper as a point of contact with Cherukara's
  materials-science background. **Peter: "the battery stuff is simply too dated for me to talk
  about confidently"** (2018–19, 7+ yrs old). Removed from the resume EXPERIENCE section and from
  the cover-letter outline. **The JES paper stays in PUBLICATIONS** — a co-authored paper in a
  list is a fact; an experience bullet is a claim he'd be asked to elaborate on.
  **General rule worth reusing: don't put anything on Peter's resume he can't defend in an
  interview, however well it maps to the JD.**
- **BlueDot LLM-eval experience entry and the AI-safety certifications CUT** — noise for an
  imaging role. That work survives only via SELECTED WRITING (demoted to last) and the repo list.
- Protein EBM work reframed as **coupling recovery from undersampled data**, not "biomedical data."

See [argonne-forge-app.md], [resume-general.md], [index-apps-and-projects.md].
