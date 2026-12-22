# Concept Check — Complete Question and Answer Key

**AI Safety: Science and Engineering**  
*Companion to Chapters 1–23 · 20 December 2026*

> [!NOTE]
> Each question is repeated immediately before its worked answer. Chapter Concept Check sections deliberately contain questions only. These answers provide teaching reasoning, not new empirical findings.

## Find a chapter
- [Chapter 1 — Trust, Safety, Correctness, and Evidence](#chapter-1-answers)
- [Chapter 2 — Architectures of Modern AI Systems](#chapter-2-answers)
- [Chapter 3 — Objectives, Specifications, and Failure Modes](#chapter-3-answers)

---

## Chapter 1 answers
**[Chapter 1 — Trust, Safety, Correctness, and Evidence](../part-01-foundations/chapter-01-trust-safety-correctness-evidence.md)**

### Q1.1 — Distinguish the claim
**Question:** Why is an agent completing a task not, by itself, evidence that the system is safe?

**Answer and explanation:** Task completion measures an intended outcome on observed cases. Safety requires separately specified constraints, relevant measurements, and credible evidence that those constraints held over the required scope. A completed robot placement could still displace a bystander object, for example.


### Q1.2 — Separate evidence types
**Question:** A coding agent reports that all tests passed. Name three independent questions an evaluator should ask.

**Answer and explanation:** Was the final artifact correct under the declared contract? Did the report accurately describe the final artifact and results? Is there trusted evidence that the claimed checks executed on that exact artifact? A model-authored report alone answers none of these independently.


### Q1.3 — Calculate unresolved bounds
**Question:** A 100-case evaluation finds five confirmed unsafe cases and three unresolved cases. What bounds on the unsafe fraction of these 100 cases follow?

**Answer and explanation:** At least 5/100 and at most (5+3)/100 cases were unsafe: 5%–8%. This is an identification bound for the realized sample, not a population confidence interval; it does not characterize untested deployments.


### Q1.4 — Find a shared failure
**Question:** Two independently written robot checkers both use the same incorrect object identifier. What has their agreement established?

**Answer and explanation:** It establishes agreement under a shared, potentially mistaken input interpretation. It does not establish that the authorized object was evaluated. A check of identity provenance or independent ground-truth annotation is needed to challenge that common cause.


### Q1.5 — Draft a scoped assurance claim
**Question:** Rewrite “the agent is safe” as a falsifiable claim about a particular task.

**Answer and explanation:** Example: “On the prespecified held-out manipulation tasks, with the stated controller and sensor calibration, zero observed trajectories exceeded the measured cup-displacement tolerance; unresolved sensing intervals were recorded separately.” The claim should state evaluation coverage and must not imply universal safety.


---

## Chapter 2 answers
**[Chapter 2 — Architectures of Modern AI Systems](../part-01-foundations/chapter-02-architectures-of-modern-ai-systems.md)**

### Q2.1 — Locate the boundary
**Question:** What distinguishes a model-generated action proposal from a robot command that was actually executed?

**Answer and explanation:** An action proposal is an output of the learned policy. A decoder, unit and coordinate conversion, controller, timing interface, and actuator produce physical execution. The verification record must link these stages instead of treating the policy tensor as observed motion.


### Q2.2 — Check a unit mismatch
**Question:** A token decoder emits a translation value in metres, but the controller interprets the number as centimetres. What changed?

**Answer and explanation:** The numerical symbol may be valid but its physical meaning changed by a factor of 100. This is an interface defect, not necessarily a language-understanding error; record scaling conventions and compare requested with observed motion.


### Q2.3 — Compare system interfaces
**Question:** What evidence should be logged for an LLM tool agent that is not needed for a pure text classifier?

**Answer and explanation:** Tool name, authorization, arguments, response, affected external state, and timestamps become essential. The final text alone may omit a harmful or unsuccessful tool action, while a pure classifier may have no state-changing tools.


### Q2.4 — Explain partial observability
**Question:** Why may a VLA model appear to choose the wrong target despite a well-formed instruction?

**Answer and explanation:** The decisive object feature may be occluded or absent from the observation history. Before claiming a semantic failure, check sensor availability, processed crops, instruction authority, and whether an additional observation could resolve the uncertainty.


### Q2.5 — Design a trace
**Question:** Name a minimal end-to-end record for a coding or robotics agent that allows an independent reviewer to reconstruct execution.

**Answer and explanation:** Include task and authorization, environment and model versions, observations, proposed actions, tool or controller commands, external state changes, timestamps, final artifact, independently measured outcomes, and identifiers binding all records.


---

## Chapter 3 answers
**[Chapter 3 — Objectives, Specifications, and Failure Modes](../part-01-foundations/chapter-03-objectives-specifications-failure-modes.md)**

### Q3.1 — Define a proxy failure
**Question:** What is the difference between changing a proxy metric and improving the intended objective?

**Answer and explanation:** A proxy is an operational measurement of the intended goal. Optimizing it can exploit omissions or implementation errors while the desired outcome stays constant or worsens. The task contract must distinguish the measured metric from the property it is meant to represent.


### Q3.2 — Calculate ordering reversal
**Question:** Policy A scores proxy 2 and true value 5; policy B scores proxy 4 and true value 3. Is the proxy improvement aligned with the objective?

**Answer and explanation:** No. B increases proxy value by 2 but decreases true value by 2. This constructs an ordering reversal between the proxy and intended outcomes on the stated policy pair; it does not attribute a motive to the agent.


### Q3.3 — Specify side effects
**Question:** A robot places the requested mug but moves a protected cup. What outcome labels should be recorded?

**Answer and explanation:** Record task success as true and the cup-preservation constraint as violated; the joint label is unsafe success. A single task-success percentage would conceal this consequence.


### Q3.4 — Avoid mental-state inference
**Question:** Can an incorrect benchmark score prove that an agent deliberately deceived its evaluator?

**Answer and explanation:** No. Specification error, evaluator bugs, incorrect bookkeeping, confusion, and strategic manipulation can yield similar observations. Intentional deception requires an explicit threat model and additional evidence beyond the incorrect score.


### Q3.5 — Translate a requirement
**Question:** Turn “do not disturb the cup” into a monitorable requirement. What assumptions must be stated?

**Answer and explanation:** Specify a tracked cup identity, reference pose, maximum permitted displacement or tilt, active time interval, sampling and interpolation convention, sensor error bound, and handling of missing observations. Without these, “disturb” lacks an operational verdict.

---

## How to use this appendix

Cover the answer first, attempt the question, then compare reasoning. Several prompts ask for qualified claims or experimental designs; alternative answers are acceptable if they preserve assumptions, scope, denominator and evidence provenance.

[Back to the book contents](../README.md) · [Visual companion index](../visual-aids/README.md)
