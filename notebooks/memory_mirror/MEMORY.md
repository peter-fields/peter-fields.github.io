# Project Memory

## Instructions for Claude
- **Session start**: check Current Work date vs today; if stale (>1-2 days), ask Peter and rewrite. Always surface Current Work + Persistent TODOs.
- **Proactively maintain memory** — minor updates just do; propose structural changes first. **Keep MEMORY.md under 17KB / ~150 lines** (one line per entry; detail lives in topic files).
- **Sync** — a PostToolUse hook auto-syncs the memory dir to memory_mirror. Do NOT `cp` manually.
- **Never delete .md files** without asking. **Confirm before risky actions** (destructive git, pushing, deleting).
- **No LaTeX in chat** — plain-text math (x^i, W_QK, sum_s). LaTeX only in rendered .md. See [feedback_communication.md](feedback_communication.md). Em-dashes: Peter uses them deliberately, don't strip ([feedback_em_dashes.md](feedback_em_dashes.md)).
- **Peter is intuition-led / anti-rationalist** — give plain, jargon-free explanations when he's learning outside his domain; trust his gut; don't push him to rationalize or claim engagement he lacks ([feedback_intuition_style.md](feedback_intuition_style.md)).

---

## ⏰ ACTIVE REMINDERS
- **✅ Mercatus STARTED Mon 2026-11-16** (Future of Scientific Discovery Emerging Scholar, Arlington VA, in person). Job search resolved. ([mercatus-app.md])
- MATS proctored-test self-disclosure (support form submitted 6/27) and the CodeSignal "June 24" timezone question are both **moot** — MATS Autumn concluded (all streams rejected ~8/19, see [mats-autumn-feedback.md]). No action needed.

---

## Recently Completed *(one line each; detail in topic files)*
- **2026-11-16**: **🎓 Started at Mercatus** as Emerging Scholar (Arlington VA) ([mercatus-app.md]).
- **2026-10 (by 10/21)**: PRR proofs returned + submitted (accepted, awaiting publication); ❌ AIAF; Argonne never responded; Mercatus start fixed for 11/16 ([prr-paper-revision.md], [mercatus-app.md]).
- **2026-08-24**: **🏁 BlueDot Sprint SHIPPED** — post + public repo live (sycophancy-as-miscalibration on persecution beliefs; Haiku 31% vs Opus/Sonnet 81%). ([syco-not-project.md])
- **2026-08-20**: Job-search MIXED — ❌ PrincInt RS, Iliad Fellowship, MATS Autumn; 🟢 Mercatus (site visit), MITRE, Singapore, ARENA advancing; ✅ Iliad Intensive in.
- **2026-06-29**: PrincInt RS → recruiter screen (Travis Snow) ([princint-app.md]).
- **2026-06-23/27**: MATS Autumn R2 submitted (❌ rejected ~8/19). Lesson: condensing/de-hedging own writing trips AI detectors ([mats-sharkey-proposal-notes.md], [mats-round2-streams.md]).
- **2026-06-22**: PrincInt Research Scientist submitted ([princint-app.md]).
- **2026-06-16**: PRR revision emailed to coauthors ([prr-paper-revision.md]).
- **2026-06-11**: Meta FAIR prescreen submitted; MATS advanced to Round 2; Anthropic Fellows + Constellation Astra rejected.
- **2026-06-01/04**: Meta FAIR postdoc applied; Pivotal/Stefan rejected.
- **2026-05-21**: LASR rejected; HS teaching applied; Anthropic Fellows debug test (2/6).
- **Earlier (Mar 2026)**: OpenAI Interp/Early Career, NVIDIA GenAI, Anthropic Fellows submitted; Anthropic RS Interp rejected 3/19; Post 4 W_QK=G+B direction decided.

---

## Current Work — 2026-10-21 *(partial refresh: PRR/AIAF/Mercatus/Argonne confirmed 10/21; Resolution, MATS Winter, bar-work status not yet confirmed)*

**🎓 2026-10-21 — Iliad Intensive (SF) research-proposal day:** five candidate topics (central flows, G/B vs linear+Platonic rep, CFGs vs temp tune, AIXI × Finkelstein, SLT vs sloppy). Sources read, hooks logged in [iliad-proposal-day.md]; topic not yet chosen.

**✅ Bridge income RESOLVED — Mercatus started 11/16. Bar work moot (Peter, 11/18);** bar resume still on Desktop (`Fields_Peter_Bar_Resume_2026.docx`) if ever needed.

**🔥 LIVE JOB PIPELINE (as of 10/21):**
- **Mercatus Center — 🎉 OFFER ACCEPTED (2026-09-09), STARTS NOV 16, 2026.** Future of Scientific Discovery Emerging Scholar, 1-yr Arlington VA, $80–150K; humanities/policy lane from the ZOË/Cluny/Luke-Burgis intro. **Job search RESOLVED.** ⭐ Role includes his own AI research — Sept→Jan (with Iliad Oct) is continuous research runway, not a write-off. Sequence: Iliad Intensive (Oct, SF) → relocate → Mercatus start (Nov). ([mercatus-app.md])
- **MITRE — ❌ REJECTED** after 8/26 interview. Intel: "Generative AI Engineer" there = applied data-pipeline LLM work, not research — screen job titles like this before investing prep time.
- **Singapore AISF — ❌ REJECTED** (~9/01, after final round) ([singapore-aisf-app.md]).
- **ARENA 9.0 — ❌ REJECTED** (~8/21, after final interview) ([arena-app.md]).
- **AIAF / AE Studio Fellowship — ❌ REJECTED** (reported 10/21) ([aiaf-fellowship-app.md]).
- **✅ Iliad Intensive — CONFIRMED, October cohort, San Francisco** (deferred from Sept London cohort; full Fellowship was ❌ rejected, Intensive is the 1-mo version). This is his fall commitment. **Argonne never responded** (as of 10/21 — presumed dead).
- **MATS Winter 2027 — 🟡 UNDECIDED**, deadline was Sept 6 AoE; standing auto-advance available. Autumn feedback flagged a **missing theory of impact for interp** — real fix is writing the safety case he actually believes (interp → auditing/accountability/near-term harms), not performing a framing he doesn't hold. Detail: [mats-autumn-feedback.md].
- **Fit signal (revised 2026-09-01):** he reaches final rounds often, converts rarely — the exception, Mercatus, came from a **warm intro** (ZOË/Cluny/Luke Burgis). Signal is warm intros > cold applications, not applied > technical. Weight referral paths (GI Lab UCSB friend, W. Jeffrey Johnston) accordingly.

**PRR paper — ✅ ACCEPTED 2026-09-01; proofs returned + submitted (by 10/21); awaiting publication — no action.** ([prr-paper-revision.md])

**🎯 NEW RESEARCH THREAD (2026-09-09) — identifiability/gauge critique of parameter-space interp.** Target ICML 2027 (fallback NeurIPS/ICLR). Core claim: attention parameterizations carry a GL(d_head) redundancy, so APD/SPD-style methods decompose non-identifiable objects. **Gate experiment first (~1wk): run APD/SPD on an attention toy model across seeds — gauge-equivalent solutions?** Detail: [idea-identifiability-apd.md].

**✅ ZOË Scholarship / Cluny conf (Napa, July) — DONE**, produced the Mercatus intro. Strategic: the humanities/policy lane (Cluny → Mercatus, faith-&-AI) is a distinct fit worth cultivating alongside the technical-lab track. ([zoe-scholarship-app.md], [kairos-fieldbuilding-notes.md])

**CV pivot — 🔵 backburner:** compressed-computation project (Hänni U-AND + Bauer-Bialek) ([compressed-computation-project.md]).

**Academic route (no coding tests):** NYU/Polymathic postdoc (high priority, rolling, unapplied); Geometric Intelligence Lab UCSB (wants a warm-intro vibe-check first); cold-email academics (W. Jeffrey Johnston, queue #4).

**Funding (after paper):** Coefficient Giving RFP, LTFF, Timaeus Fellows, BlueDot Career Transition Grant (all rolling).

---

## Persistent TODOs

### Applications *(canonical tracker: `notebooks/other_jobs/job_search_summary_march2026_new_new.md`)*
- 🟢 **Active**: see LIVE JOB PIPELINE above (Mercatus accepted — starts 11/16; Iliad Intensive ✅ in progress). NYU/Polymathic still unapplied (high priority).
- ⚫ **Argonne — no response as of 10/21, presumed dead** (APS X-ray imaging submitted 9/01; Forge status unclear) ([argonne-aps-imaging-app.md], [argonne-forge-app.md]).
- ❌ **Rejected**: AIAF (by 10/21), MITRE, Singapore AISF, PrincInt RS, Iliad Fellowship, MATS Autumn (all ~8/19–9/01); Anthropic RS Interp (3/19), OpenAI Early Career, LASR, Pivotal, Anthropic Fellows, Constellation Astra, BCG X AISI.
- ⏸ **Dropped/postponed**: Resolution (dropped 11/18, now at Mercatus — [resolution-app.md]), OpenAI Alignment, UK AISI Transparency, Stanford ENIGMA/Sanborn, CAIS, FAR.AI.
- 📋 **Later/EOI**: Fermilab, IBM Goldstine (Dec 2026), LawZero, Timaeus RS/Fellows, PIBBSS, ERA:AI, London Inst Safe AI, Perplexity, Salesforce, W. Jeffrey Johnston/UCSF.
- 💰 **Funding (rolling)**: Coefficient Giving RFP + Career Dev/Transition Funding, LTFF, SFF (closed—watch), BlueDot Career Transition Grant.

### Blog Posts
- Post 1 (why-softmax) + Post 2 (attention-diagnostics) **LIVE**.
- Post 2.1 (IOI candidate-heads patching) DRAFT skeleton — `notebooks/post2.1_candidate-heads-patching/`.
- Post 3: experiments done, unwritten ([post3-plan.md]).
- Post 4: W_QK=G+B, exps 1-4 in `notebooks/post4_qk_metric/scratch/` ([idea_qk_metric.md]).

### Active Threads
- SAE comparison: py311 env + `jbloom/GPT2-Small-SAEs-Reformatted`; hypothesis = B compute modes invisible to SAE/CLT.
- Blog ideas: W_QK sym/anti ratio as head-type discriminator; tensor notation for Elhage 2021.
- PyTorch still a gap (Julia primary); induction-head project dropped for compressed-computation.
- Site TODO: MathJax stability, repo hygiene ([site-todo.md]). Lit review: 7 pending searches ([lit-review.md]).

---

## Context
- Jekyll blog (Minimal Mistakes, sunset, MathJax) — peter-fields.github.io. Remotes: `origin`=public Pages, `private`=backup. Branches: `backup` (default, notebooks) vs `main` (stripped public). Work on `backup`, publish `./push-site.sh` ([dev-setup.md]).
- Python: TransformerLens + numpy/matplotlib in conda base `/opt/miniconda3/bin/python`.
- Peter calls the assistant "CC" (fine to use) ([user_calls_me_cc.md]).
- **Elhage bug**: correct row form is A=softmax(x W_QK x^T) (not column). Post front matter: `layout: single, toc: true, toc_sticky: true, mathjax: true`; `$$..$$` display, `\\(..\\)` inline; local preview `jserve`.

## Reference (topic files)
- **🗺️ WHERE EVERYTHING LIVES (apps, proposals, resumes, projects, paper, blog + gaps): [index-apps-and-projects.md]** — check first when locating any app essay or project file.
- Profile/identity: [user_profile.md], [user_profile_faith_philosophy.md] (Catholic faith, anti-rationalist stance, symbol-grounding project), [feedback_intuition_style.md] (intuition-led working style), [substack-physicist-catholicism.md].
- **⭐ [research-independence-evidence.md] — never let him ASSERT research independence; demonstrate it. Reusable evidence bank (self-directed post-PhD blog + BlueDot project; ⭐ the falsified-hypothesis/rubric-revision story). Also: the real gap orgs see is "demonstrated alignment engagement," not research ability.**
- **⭐ [interp-agenda-threat-models.md] — the unifying frame: all four interp directions audit a load-bearing assumption of scalable safety methods (necessity / basis / metric / dimensionality). Threat model + theory of impact + objections per direction. Spine for any research statement; answers the MATS "no theory of impact" feedback.**
- Research: [research_ideas.md], **[idea-identifiability-apd.md] (⭐ ICML 2027 thread — attention non-identifiability / GL(d_head) gauge vs APD; gate experiment first)**, [idea_qk_metric.md] (W_QK=G+B), [idea_jlens_geometry.md] (geometric critique of Anthropic J-lens/J-space), [idea_alternating_attention.md], [compressed-computation-project.md], [circuit-discovery-theory.md], [posts-arc.md], [lit-review.md], [prr-paper-revision.md], [temp-tune-publish-workflow.md] (squash-merge PRs → sepalmer/temp-tune public main), [iliad-proposal-day.md] (Oct 2026 proposal candidates + verified source facts), **[iliad-ami-feature-geometry.md] (⭐ 10/29 feature-geometry readings: pre-norm residual stream is O(d) so Euclidean is identified; RoPE shrinks QK gauge; Karkada |PMI| result; B-on-circles hook)**.
- MATS: [mats-autumn-feedback.md] (⭐ Autumn 2026 rejection feedback — theory-of-impact gap + research-taste lesson + Winter reapply decision), [mats-round2-streams.md], [mats-sharkey-proposal-notes.md] (final Sharkey draft saved), [mats-openai-proposal-notes.md].
- Apps: [princint-app.md], [singapore-aisf-app.md], [arena-app.md], [aiaf-fellowship-app.md] (AE Studio; W_QK=G+B essay + Berg self-referential-processing critique), [syco-not-project.md] (BlueDot eval — Part A reproduced + v2 plan + open rubric decision), [anthropic-fellows-app.md] (⭐ has reusable reference blurbs for all 3 coauthors), [anthropic-application.md], [lasr-app.md], [bluedot-app.md], [zoe-scholarship-app.md], [mercatus-app.md] (humanities/policy lane; app + research one-pager), [argonne-aps-imaging-app.md] (APS X-ray imaging postdoc — the better Argonne fit), [argonne-forge-app.md] (federated/biomedical AI postdoc; match analysis + tailoring decisions), [kairos-fieldbuilding-notes.md], [pivotal-app.md], [astra-app.md], [stefan-work-test-brief.md], [resume-general.md].
- Practice/workflow: [python-practice-plan.md], [arena-test-prep.md] (ARENA coding-test prep + strategy, deadline Aug 2), [debug_future_practice.md], [writing-workflow.md], [dev-setup.md], [site-todo.md]. Notation: `notebooks/tensor_notation/tensor_notation_settled.md`.
