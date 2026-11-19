---
name: argonne-forge-app
description: "Argonne National Lab postdoc — AI for Biomedical Discovery (Forge project, req 422855, Lemont IL): tailored resume built 2026-08-26, match analysis, and the gaps to close."
metadata: 
  node_type: memory
  type: project
  originSessionId: 1bf9c5be-cd24-473f-a263-4acde45df538
  modified: 2026-08-26T20:25:52.866Z
---

# Argonne — Postdoctoral Appointee, AI for Biomedical Discovery (req 422855)

Lemont, IL (commutable from Chicago). $72,879–$121,465. Posted 30+ days ago — **apply soon**.
Project **Forge**: multimodal **federated learning** for biomedical discovery — learning across
distributed data without centralizing sensitive data. Two postdocs being hired.

**Application uploads:** one "CV/Resume and Supporting Documents" field that also accepts a
**cover letter** (optional) and requires **documentation of the doctoral degree**.
✅ **Peter has the diploma in hand (confirmed 2026-08-26)** — reusable for any postdoc
application that asks for degree proof.

**Tailored resume:** `notebooks/other_jobs/Fields_Peter_Resume_argonne.docx` (built 2026-08-26
from `general_resumes/Fields_Peter_Resume_2026_08_24.docx` by rebuilding document.xml against the
original formatting templates — Peter's visual template preserved; PDF still needs exporting).

## Match analysis
**Strong (lead with these):** biological sequence data = genuine omics-adjacent biomedical data;
model **evaluation / generalization / failure modes** is his actual research through-line and maps
directly onto their "evaluate robustness, generalizability, data readiness across heterogeneous
sites"; **Slurm/HPC + multi-GPU** distributed compute; **open-source reproducibility repos**
(temp-tune, toysector, persecution-belief dataset) hits their open-source + reproducible-workflow
preferred quals; publication + interdisciplinary-communication record; foundation-model hands-on
(TransformerLens diagnostics, 216-generation rubric-graded 3-model LLM eval).

**Gaps (real, in rough priority order):**
1. **Federated learning + privacy-preserving ML — zero.** This is the core of the role.
2. **APPFL is Argonne's own FL framework** (listed first among preferred). Highest-leverage move
   available: run APPFL (or Flower) on a public biomedical dataset, push a small public repo,
   add it to the resume. Converts the top preferred qual from "none" to "here's a repo."
3. Containers / Docker / Kubernetes / Apptainer — likely gap.
4. Multimodal *biomedical* breadth (imaging, EHR/clinical, pathology) — he has sequence/omics only.
5. PyTorch depth — Julia is his primary language.

**Cover-letter bridge (do NOT put on the resume — it's a stretch there):** KL divergence and
information-theoretic bounds are the mathematical core of differential-privacy accounting
(Rényi DP); his distributed HPC training + cross-site model-evaluation work is the honest
adjacency to federated training.

## Tailoring decisions made (flag if revisiting)
- Title line → "Machine Learning Researcher | Computational Physicist | Generative Models for
  Biological Data" (dropped "Applied Interdisciplinary Scientist"; kept a physics identity since
  Argonne is a physics lab).
- **Python listed before Julia**, and the underlined "my main language" tag on Julia was dropped —
  their req says "strong programming skills in Python." Not a false claim (no expert label), but
  it's a judgment call Peter should sign off on.
- Added new sections: **RESEARCH SOFTWARE & OPEN SOURCE**, **CERTIFICATIONS**, **AFFILIATIONS**
  (affiliations restored from the older nvidia-tailored version — they're biology institutes).
- Added a **BlueDot Impact Technical AI Safety Project** experience entry, framed as *evaluation
  methodology* (matched-pair design, rubric grading, replicate sampling) rather than AI safety.
- Education line gained a one-line research description — **Peter should verify the wording**.
- Interp/AI-safety framing deliberately de-emphasized relative to biological-data modeling.

See [index-apps-and-projects.md], [resume-general.md].
