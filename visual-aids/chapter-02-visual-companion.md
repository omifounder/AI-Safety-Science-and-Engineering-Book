# Chapter 2 — Visual Learning Companion

**Chapter 2 — Architectures of Modern AI Systems** · *Seven concept storyboards*

[Read Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md) · [All visual companions](README.md) · [Answer key](../appendices/concept-check-answers.md)

> [!IMPORTANT]
> These original educational illustrations summarize concepts and conditional mechanisms. They are not experimental measurements or substitutes for the chapter’s mathematical arguments.

## Visual concept map

![Chapter 2 visual concept map](figures/ch02/overview.png)

[Editable SVG source](figures/ch02/overview.svg)

## Section-by-section concept inventory

The following main sections are addressed by the visual tour; extended derivations, code details and source-critical qualifications remain in the full chapter.

- 2.1 Four layers of a system-level description
- 2.2 Autoregressive language models: likelihood is not a verdict
- 2.3 From model outputs to agent trajectories
- 2.4 Partially observed systems and physical feedback
- 2.5 VLA models: the same concept, several action-generation interfaces
- 2.6 Monitors and checkers occupy different architectural roles
- 2.7 Concept to Code: separate proposal, authorization, execution, and verification
- 2.8 Failure modes that cross architectural boundaries

## Illustrated concept walkthrough

### Scene 1 — The model is only one layer

![Chapter 2 visual explanation 1: The model is only one layer](figures/ch02/scene-01.png)

**Read the picture:** A system can fail after producing a valid model output.

**Boundary to remember:** Do not infer execution from a proposed action.

*[Editable SVG](figures/ch02/scene-01.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

### Scene 2 — Language generation is not truth verification

![Chapter 2 visual explanation 2: Language generation is not truth verification](figures/ch02/scene-02.png)

**Read the picture:** High-likelihood text may be useful without satisfying a truth condition.

**Boundary to remember:** Fluent reasoning is not proof of correct computation.

*[Editable SVG](figures/ch02/scene-02.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

### Scene 3 — An agent changes external state

![Chapter 2 visual explanation 3: An agent changes external state](figures/ch02/scene-03.png)

**Read the picture:** The action log and changed external state are part of the assessed system.

**Boundary to remember:** A final chat reply can hide an earlier tool-side effect.

*[Editable SVG](figures/ch02/scene-03.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

### Scene 4 — Partial observability changes decisions

![Chapter 2 visual explanation 4: Partial observability changes decisions](figures/ch02/scene-04.png)

**Read the picture:** A camera view or text trace may omit decision-critical information.

**Boundary to remember:** Do not diagnose semantic confusion before checking available evidence.

*[Editable SVG](figures/ch02/scene-04.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

### Scene 5 — Action tokens need physical meaning

![Chapter 2 visual explanation 5: Action tokens need physical meaning](figures/ch02/scene-05.png)

**Read the picture:** Model outputs must be decoded through an explicit action contract.

**Boundary to remember:** The same number can request different motions under different units.

*[Editable SVG](figures/ch02/scene-05.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

### Scene 6 — Two clocks in a VLA policy

![Chapter 2 visual explanation 6: Two clocks in a VLA policy](figures/ch02/scene-06.png)

**Read the picture:** Generating 50 future actions does not mean executing all 50 before replanning.

**Boundary to remember:** Model sampling time is not physical controller time.

*[Editable SVG](figures/ch02/scene-06.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

### Scene 7 — Monitoring and evaluation do different jobs

![Chapter 2 visual explanation 7: Monitoring and evaluation do different jobs](figures/ch02/scene-07.png)

**Read the picture:** A monitor recommends action; an evaluator assesses what happened.

**Boundary to remember:** Never use the monitor judgment as its own ground truth.

*[Editable SVG](figures/ch02/scene-07.svg) · [Return to Chapter 2](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)*

---

## Use the visual companion as a study aid

Try explaining each scene aloud without reading its caption. Then identify which mathematical assumption, empirical observation or implementation check would be needed before treating the picture as a safety claim.

[Chapter 2 concept-check questions](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md) · [Questions and worked answers at the end of the book](../appendices/concept-check-answers.md) · [Book contents](../README.md)
