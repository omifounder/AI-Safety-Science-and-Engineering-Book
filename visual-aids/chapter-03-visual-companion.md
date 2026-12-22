# Chapter 3 — Visual Learning Companion

**Chapter 3 — Objectives, Specifications, and Failure Modes** · *Seven concept storyboards*

[Read Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md) · [All visual companions](README.md) · [Answer key](../appendices/concept-check-answers.md)

> [!IMPORTANT]
> These original educational illustrations summarize concepts and conditional mechanisms. They are not experimental measurements or substitutes for the chapter’s mathematical arguments.

## Visual concept map

![Chapter 3 visual concept map](figures/ch03/overview.png)

[Editable SVG source](figures/ch03/overview.svg)

## Section-by-section concept inventory

The following main sections are addressed by the visual tour; extended derivations, code details and source-critical qualifications remain in the full chapter.

- 3.1 Five recurring safety problems
- 3.2 Intended reward versus proxy reward
- 3.3 Three different failures that can produce a wrong score
- 3.4 Requirements as predicates over execution
- 3.5 Optimize expected cost or enforce a per-trajectory constraint?
- 3.6 Failure-mode taxonomy across the four domains
- 3.7 Research examples: different interventions target different mismatches
- 3.8 Concept to Code: make the mismatch observable
- 3.9 What a strong specification still cannot solve

## Illustrated concept walkthrough

### Scene 1 — Five ways objectives go wrong

![Chapter 3 visual explanation 1: Five ways objectives go wrong](figures/ch03/scene-01.png)

**Read the picture:** Failure mechanisms require different measurements and interventions.

**Boundary to remember:** One universal safety score may hide incompatible risks.

*[Editable SVG](figures/ch03/scene-01.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

### Scene 2 — A proxy improvement can be reversed

![Chapter 3 visual explanation 2: A proxy improvement can be reversed](figures/ch03/scene-02.png)

**Read the picture:** Maximizing a proxy can move away from the intended objective.

**Boundary to remember:** This arithmetic does not by itself establish deliberate deception.

*[Editable SVG](figures/ch03/scene-02.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

### Scene 3 — Three places for a bad score

![Chapter 3 visual explanation 3: Three places for a bad score](figures/ch03/scene-03.png)

**Read the picture:** An attractive reported metric can fail before any agent behavior is interpreted.

**Boundary to remember:** Independent reimplementation cannot fix an inadequate objective.

*[Editable SVG](figures/ch03/scene-03.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

### Scene 4 — Requirements become predicates

![Chapter 3 visual explanation 4: Requirements become predicates](figures/ch03/scene-04.png)

**Read the picture:** Translate informal constraints into measurable, time-indexed conditions.

**Boundary to remember:** Missing sensor data is not a satisfying trajectory.

*[Editable SVG](figures/ch03/scene-04.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

### Scene 5 — Margins tell more than pass/fail

![Chapter 3 visual explanation 5: Margins tell more than pass/fail](figures/ch03/scene-05.png)

**Read the picture:** Robustness values report distance to a specified predicate boundary.

**Boundary to remember:** Unscaled margins from different units are not interchangeable.

*[Editable SVG](figures/ch03/scene-05.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

### Scene 6 — Mean risk differs from worst case

![Chapter 3 visual explanation 6: Mean risk differs from worst case](figures/ch03/scene-06.png)

**Read the picture:** An expected-cost bound need not protect every single trajectory.

**Boundary to remember:** Rare events cannot be dismissed by a low mean.

*[Editable SVG](figures/ch03/scene-06.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

### Scene 7 — Intervention depends on mismatch

![Chapter 3 visual explanation 7: Intervention depends on mismatch](figures/ch03/scene-07.png)

**Read the picture:** Choose a control that acts on the failure mechanism identified.

**Boundary to remember:** Do not claim a training improvement repairs a broken evaluator.

*[Editable SVG](figures/ch03/scene-07.svg) · [Return to Chapter 3](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)*

---

## Use the visual companion as a study aid

Try explaining each scene aloud without reading its caption. Then identify which mathematical assumption, empirical observation or implementation check would be needed before treating the picture as a safety claim.

[Chapter 3 concept-check questions](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md) · [Questions and worked answers at the end of the book](../appendices/concept-check-answers.md) · [Book contents](../README.md)
