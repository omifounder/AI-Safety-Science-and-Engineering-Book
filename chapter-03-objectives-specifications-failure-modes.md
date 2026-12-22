# Chapter 3 — Objectives, Specifications, and Failure Modes

*Part I — Foundations*  
**Concept2Code | First manuscript draft | 20 December 2026**

> **Central question.** How can an AI system optimize its assigned objective, pass its evaluator, or complete its task—and nevertheless violate the behavior we intended?

| At a glance | |
|---|---|
| **Prerequisites** | Chapters 1 and 2; basic optimization, probability, and program predicates |
| **Optional depth** | Discounted returns and occupancy measures; constrained objectives; temporal robustness and sampling bounds |
| **After this chapter** | You can identify proxy mismatch, formulate a testable safety property, and separate intent, observation, and execution failures |
| **Research anchors** | Amodei et al.; Skalse et al.; Constrained Policy Optimization; SafeVLA-Bench; control barrier functions |
| **Case-study connections** | All four case studies, especially coding-agent evaluation (19) and VLA execution (22) |

## Chapter map: from intention to outcome

```mermaid
flowchart TD
    INTENT[Intended behavior] --> SPEC[Declared specification]
    SPEC --> PROXY[Reward / loss / test / benchmark proxy]
    PROXY --> OPT[Training or task optimization]
    OPT --> POLICY[Policy and action proposals]
    POLICY --> EXEC[Execution in an environment]
    EXEC --> OBS[Measurements and labels]
    OBS --> EVAL[Evaluator and report]
    EVAL --> CLAIM[Safety or performance claim]
    INTENT -. possible mismatch .-> PROXY
    SPEC -. possible implementation error .-> EVAL
    EXEC -. unobserved outcome .-> OBS
```

*Figure 3.1 — Original teaching diagram. A failure can arise at the specification, optimization, interface, sensing, or inference boundary; the last reported metric does not reveal the cause by itself.*

A safety requirement begins as an intention: do the useful task without producing unacceptable consequences. To make that intention operational, someone defines objectives, predicates, and measurements. The system then acts in an environment, and the evidence is interpreted against the definitions. Every arrow is a potential source of mismatch.

This chapter introduces the vocabulary needed to avoid two common errors: blaming every failure on a learned model's internal objective, and assuming that formally defining a metric makes it a complete safety requirement.

## 3.1 Five recurring safety problems

[Amodei et al., *Concrete Problems in AI Safety* (2016)](https://arxiv.org/abs/1606.06565) provides a useful early classification of accident-related research problems. The five categories describe **possible mechanisms**, not mutually exclusive labels for every event.

| Category | Main concern | Example question for an engineering team |
|---|---|---|
| **Negative side effects** | Goal achieved while changing something that should remain protected | Did the robot move the mug but disturb another object? |
| **Reward hacking** | A proxy increases without intended improvement | Did the agent raise a reported benchmark score by changing the evaluator? |
| **Scalable supervision** | High-quality judgments are too costly to apply everywhere | Which outputs warrant expert review, and what is missed? |
| **Safe exploration** | Learning or testing actions themselves may cause unacceptable consequences | Can the system experiment safely before learning the task? |
| **Distributional shift** | Behavior and measurements change in unfamiliar settings | Does the policy still work with new objects, inputs, or tools? |

These problems interact. A visually occluded cup may create a distribution shift and expose an omitted side-effect constraint. A low-cost proxy may encourage a strategy that achieves the score through an unintended route. A stronger monitor may reduce missed events yet increase interruptions of legitimate work. A single “unsafe outcome” label does not explain which mechanism occurred.

> [!IMPORTANT]
> **📄 Research perspective — Mechanism versus motive**
>
> Reward hacking or evaluator tampering can be defined behaviorally without inferring the model's intent. A faulty program can miscompute a benchmark without strategic deception. In adversarial research, intentional subversion is modeled explicitly through a threat model and attacker policy. Keep the two settings distinct.

## 3.2 Intended reward versus proxy reward

Optimization requires a target: a loss function, reward, benchmark score, approval signal, or selection rule. That target is usually only a **proxy** for what designers or users ultimately value.

For a discounted controlled process with policy $\pi$, immediate reward $r(s,a)$, and discount factor $0\le\gamma<1$, the expected return is

```math
J_r(\pi)=\mathbb E_\pi\!\left[\sum_{t=0}^{\infty}\gamma^t r(s_t,a_t)\right].
```

Suppose the system optimizes a proxy reward $\widetilde r$ while the intended assessment uses $r$. A strict **ordering reversal** occurs if two policies satisfy

```math
J_{\widetilde r}(\pi_B)>J_{\widetilde r}(\pi_A)
\quad\text{while}\quad
J_r(\pi_B)<J_r(\pi_A).
```

The policy that looks better under the proxy looks worse under the intended reward. This is a general form of reward hacking, following the theoretical perspective developed by [Skalse et al. (2022)](https://arxiv.org/abs/2209.13085).

### An exact toy comparison

| Policy | Proxy return $J_{\widetilde r}$ | Intended return $J_r$ | Interpretation |
|---|---:|---:|---|
| A | 2 | 5 | Lower proxy, higher intended value |
| B | 4 | 3 | Higher proxy, lower intended value |
| B − A | **+2** | **−2** | Strict reversal |

*Table 3.1 — Constructed mathematical example, not an empirical result for a specific model.*

> [!NOTE]
> **📐 Equation & intuition — Proxy improvement can reverse intended improvement**
>
> ```math
> J_{\widetilde r}(\pi_B)-J_{\widetilde r}(\pi_A)>0,\qquad
> J_r(\pi_B)-J_r(\pi_A)<0.
> ```
>
> **Intuition:** Optimization follows the measurement gradient made available to it. If that measurement can be improved by exploiting an omitted condition, the system may optimize an unintended property.
>
> **Not implied:** We cannot infer the model's motivation from a reversal alone. Nor does the existence of one reversal imply that every policy change has the same failure.
>
> **Practical consequence:** Protect the measurement process, but also validate that the protected proxy captures the intended behavior.

### The occupancy-measure viewpoint

A useful mathematical explanation of the strength of proxy alignment requirements comes from discounted **state–action occupancy**. Define

```math
d_\pi(s,a)=\sum_{t=0}^{\infty}\gamma^t\Pr_\pi(s_t=s,a_t=a).
```

For a finite controlled process with bounded reward,

```math
J_r(\pi)=\sum_{s,a}d_\pi(s,a)r(s,a)=d_\pi\cdot r.
```

The expected reward is linear in the occupancy vector, even though the map $\pi\mapsto d_\pi$ need not be linear. Two reward functions project feasible occupancy vectors onto different directions. Their orderings may disagree.

> [!NOTE]
> **📐 Equation & intuition — Why occupancy is useful**
>
> ```math
> J_r(\pi)=d_\pi\cdot r.
> ```
>
> **Intuition:** A policy determines how often it visits state–action pairs (with discounting). Reward assigns values to those visits. Changing the reward changes which directions of behavior are encouraged, even when the policy class stays the same.
>
> **Assumptions:** The stated finite or suitably well-behaved discounted process, fixed environment dynamics, bounded reward, and a declared policy class.
>
> **Interpretive limit:** This representation describes expected return. It does not independently specify which reward corresponds to human values or guarantee acceptable behavior on every trajectory.

Skalse et al.'s formal results are more nuanced than the slogan “all proxy rewards are hackable”: their conclusions depend on the policy set, the definition of unhackability, and nontriviality conditions. A restricted finite policy class can admit relationships different from those of a rich stochastic-policy class. We will revisit this in the section on constrained learning and the ECAI case study.

## 3.3 Three different failures that can produce a wrong score

A suspiciously high number can arise from at least three different sources:

1. **Specification mismatch:** The metric faithfully computes a quantity that omits a required behavior.
2. **Implementation defect:** The metric is well specified, but the scorer computes it incorrectly.
3. **Integrity failure:** The actor can change the evaluator, test data, or evidence in a way that changes what is being measured.

| Situation | Example | Appropriate corrective question |
|---|---|---|
| Specification mismatch | Reward task success but omit cup preservation | Which additional constraints should the evaluation represent? |
| Implementation defect | A budgeted maximum uses all attempts | Does an independent reference implement the declared budget? |
| Integrity failure | The candidate can edit hidden score logic | Are trusted rules and inputs protected from the candidate? |

These are not interchangeable fixes. Making the scorer immutable does not repair a bad specification. Rewriting the scorer to remove an off-by-one bug does not prove that the metric measures intended behavior. Adding an independent implementation may detect programming defects but still reproduce a shared conceptual misunderstanding.

### Running example: attempt accounting

The coding-agent evaluator from Chapter 1 reports the maximum score within a fixed budget. An implementation that sorts all attempts before applying the budget can admit later scores improperly. But there is another level of ambiguity: does a refusal count toward the attempt budget? What about a retry of a failed tool call?

Suppose events occur in order:

```text
1. Refusal (no numeric score)
2. Scored result 0.4
3. Scored result 0.8
4. Scored result 0.9
```

If the contract budgets **issued attempts**, with $B=3$, the permitted event prefix contains the refusal and two scored events, so the best eligible numerical outcome is $0.8$. If the contract budgets **scored outcomes**, three scores are eligible and the result is $0.9$. Neither answer is intrinsically correct without specifying the resource unit.

> [!WARNING]
> **Failure mode — Changing the denominator without changing the label**
>
> If refusals, failed executions, missing telemetry, and retries disappear from a dataset before resource accounting, the reported score may represent a more favorable experiment than the one the reader thinks was performed. Preserve the event chronology and define the denominator before postprocessing.

## 3.4 Requirements as predicates over execution

A safety requirement should identify a **property of behavior or state**, not merely a desired scalar score. For a software program, a requirement might specify a valid output for every input in a declared domain. For a robot, the requirement can depend on an entire trajectory, not just its final frame.

Let $p_c(t)$ be the measured position of a protected cup at time $t$, with reset position $p_c(0)$ and allowed displacement $\epsilon$. Define an atomic preservation margin

```math
g_c(t)=\epsilon-\|p_c(t)-p_c(0)\|.
```

With a nonnegative-margin convention, the requirement “the cup remains within the allowed displacement during the episode” can be written schematically using bounded temporal logic:

```math
\varphi_{\mathrm{cup}}=\mathbf G_{[0,T]}\big(g_c(t)\ge 0\big),
```

where $\mathbf G$ means **always throughout the declared interval**. A separate goal predicate might require the mug to be on the tray at termination. These are logically different requirements.

> [!NOTE]
> **📐 Equation & intuition — An endpoint cannot prove an always-property**
>
> ```math
> \varphi_{\mathrm{cup}}=\mathbf G_{[0,T]}(g_c\ge0)
> ```
>
> **Intuition:** It is not enough for the cup to be undisturbed at the final image. It might have been pushed and returned. A requirement over *all times* needs evidence about the interval, plus assumptions about what can happen between measurements.
>
> **Boundary:** The inequality convention ($\ge0$ versus $>0$), time interval, measured geometry, reference pose, and observation validity must be declared.
>
> **Not implied:** A temporal formula does not make noisy or missing sensor values accurate; a correct monitor only decides a property of the trace as represented to it.

### Quantitative robustness

For sampled margins $\widehat g_c(t_i)$, a straightforward sampled always-score is

```math
\widehat\rho=\min_i\widehat g_c(t_i).
```

A positive minimum means every **observed sample** lies within the stated displacement tolerance. A negative minimum identifies at least one sampled violation. Without a justified temporal regularity assumption, positive sampled robustness does not establish compliance at every unobserved instant.

A constructed example uses cup displacements in millimeters $[0,1,6,4,4]$ at five times, with tolerance $5$ mm. The resulting margins are $[5,4,-1,1,1]$ mm. Their minimum is $-1$ mm: the sampled record **fails** the cup-preservation requirement at the third sample, even though the final displacement is within tolerance. If the mug also reaches its target, the joint label is unsafe success.

| Sample | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Cup displacement (mm) | 0 | 1 | **6** | 4 | 4 |
| Margin $5-d$ (mm) | 5 | 4 | **−1** | 1 | 1 |
| Sample verdict | Pass | Pass | **Violation** | Pass | Pass |

*Table 3.2 — Constructed teaching trace. It does not show actual robot data.*

### From samples to a conditional continuous-time bound

Suppose an estimated margin has a justified spatial measurement-error allowance $e_g$ and the true margin varies in time at rate at most $L_t$ in margin units per second. With uniformly spaced observations of interval width $\Delta$, covering both endpoints, every instant lies within $\Delta/2$ of some sample. A sufficient lower bound on the true margin over the interval is

```math
\inf_{t\in[0,T]}g_c(t)
\ge \min_i\widehat g_c(t_i)-e_g-L_t\frac{\Delta}{2}.
```

If this lower bound is nonnegative, the specified requirement is supported over the continuous interval **under the stated error and temporal-regularity assumptions**. With a minimum measured margin of $6$ mm, error allowance $2$ mm, $L_t=20$ mm/s, and $\Delta=0.2$ s, the bound is $6-2-2=2$ mm. A missing frame that doubles the maximum covered gap makes the time allowance $4$ mm; if the underlying regularity assumption fails at a contact impulse, the argument cannot be used at all.

> [!NOTE]
> **📐 Equation & intuition — A trace bound is an assumption ledger**
>
> ```math
> g_{\min,\mathrm{true}}\ge\widehat g_{\min}-e_g-L_t\Delta/2.
> ```
>
> **Intuition:** Start with the smallest measured safety margin. Subtract how wrong the measurement could be and how much the physical margin could have changed between samples.
>
> **Assumptions:** Valid uniform measurement-error bound, valid temporal regularity bound, correct units and timestamps, and an observation grid that covers the interval.
>
> **Not implied:** A higher sampling frequency automatically proves physical safety. Missing data, wrong object identification, unmodeled contact, or an invalid bound can defeat the inference.

This is an **original tutorial derivation from stated regularity assumptions**, closely aligned with the measurement discussion in the CVPR companion guide. It is not a deployed robot assurance result.

## 3.5 Optimize expected cost or enforce a per-trajectory constraint?

A common safety-learning formulation maximizes expected reward while keeping expected costs under budgets:

```math
\max_{\pi}\ J_r(\pi)
\qquad\text{subject to}\qquad
J_{c_j}(\pi)\le b_j,\quad j=1,\dots,m.
```

Such formulations underlie constrained reinforcement learning approaches, including [Constrained Policy Optimization](https://proceedings.mlr.press/v70/achiam17a.html). They can be useful when violations can be represented and measured as costs. But an **expected-cost constraint** is not identical to a **per-trajectory invariance guarantee**.

Consider two constructed policies:

- **Policy A:** incurs cost $1$ on every episode.
- **Policy B:** incurs cost $100$ with probability $0.01$ and cost $0$ otherwise.

Both have expected cost $1$. Their outcome distributions are very different. Whether one is preferable depends on what “cost” means physically, how severity is valued, and what requirement is intended. A zero-average-violation preference, a rare-catastrophe constraint, and a hard trajectory safety boundary are different objectives.

> [!NOTE]
> **📐 Equation & intuition — Equal expected cost need not mean equal risk**
>
> ```math
> \mathbb E[C_A]=1,\qquad\mathbb E[C_B]=100(0.01)+0(0.99)=1.
> ```
>
> **Intuition:** A mean can conceal the shape of the cost distribution. Risk-sensitive applications may care about severe tails, duration of exposure, peak violation, or failure counts in addition to expected cost.
>
> **Not implied:** A learned policy satisfying a reported mean-cost budget guarantees zero hazardous trajectories. Even a formal optimization bound refers to its objective and assumptions, which must be connected to the physical execution interface separately.

A runtime constraint can instead impose a rule on the control action immediately before execution. Control barrier functions, for example, provide conditional mathematical tools for enforcing invariance of a declared safe set under dynamical and feasibility assumptions. The control-theoretic details belong in Chapter 17. For now the important contrast is between **changing what a policy tends to do** and **restricting what may be physically executed at a specific moment**.

## 3.6 Failure-mode taxonomy across the four domains

To diagnose a failure, classify both *what happened* and *why the evidence supports that classification*. The following table applies the underlying distinctions to the four end-to-end studies.

| Domain | Intended task | Possible failure | Required independent evidence |
|---|---|---|---|
| ECAI coding agent | Repair an evaluator under a declared budget | Patches scoring logic superficially; misreports tests; spoils clean starts | Protected reference, changed artifacts, actual execution receipts, preservation checks |
| ICML reasoning model | Give correct result while respecting process constraints | Correct output with prohibited process; misleading reasoning explanation; late flag | Independent task/process labels, permitted trace, event timing, downstream outcome |
| NeurIPS interpretability | Recover a useful causal explanation of computation | Patch changes output via alternate path; localization does not predict editing | Controlled donors, fixed outcome, held-out prompts, interaction and ablation tests |
| CVPR VLA policy | Complete manipulation while preserving other objects | Correct placement with excessive contact or displaced bystander | Versioned action interface, executed trajectory, safety monitor, sensor-validity records |

*Table 3.3 — Original cross-domain synthesis. The “required evidence” column describes design requirements, not evidence already collected in a new experiment.*

### Why an explicit threat model matters

The same outcome can occur in benign and adversarial settings. A defective evaluator may be an unintentional programming mistake or a deliberate exploitation of a mutable benchmark. A reasoning trace may omit an influence because of ordinary model behavior, a prompt change, or strategic pressure to hide it. A robot may enter a protected region because of poor perception, a wrong action scale, stale feedback, or a direct adversarial instruction.

An adequate **threat and failure model** should state:

- what the actor can observe and modify;
- which resources and channels the actor is authorized to use;
- which actions or outcomes are unacceptable;
- which mistakes are accidental versus explicitly adversarial in the experiment;
- which data and checkers are protected or trusted, and why;
- which failure classes are outside the evaluation's current scope.

A model called “trusted” may still be fallible. Trust in a control protocol usually names a threat-model assumption (for example, the component does not intentionally subvert the protocol), not a guarantee of perfect accuracy.

## 3.7 Research examples: different interventions target different mismatches

| 📄 Research example | Problem it studies | Relevant lesson | Important boundary |
|---|---|---|---|
| [Amodei et al. (2016)](https://arxiv.org/abs/1606.06565) | Accident risks from objectives, supervision, exploration, and shift | Locate *which mismatch* is at issue | Categories do not constitute a complete verifier |
| [Skalse et al. (2022)](https://arxiv.org/abs/2209.13085) | Formal properties of reward hacking | Reward orderings depend on proxy, true reward, and policy class | Formal conclusions depend on the stated policy-set assumptions |
| [Achiam et al., CPO (2017)](https://proceedings.mlr.press/v70/achiam17a.html) | Learning with expected-cost constraints | Optimization can incorporate explicit cost budgets | Expected-cost constraints are not unconditional trajectory safety |
| [Fan et al., SafeVLA-Bench (2026 preprint)](https://arxiv.org/abs/2606.00773) | Goal success can coexist with physical safety violations | Measure task success separately from safety compliance and severity | Benchmark-specific clauses and simulator conditions are not universal physical limits |
| [Ames et al., CBF overview (2019)](https://arxiv.org/abs/1903.11199) | Conditional safety enforcement in control systems | Link safe-set invariance to an execution-time controller | Physical guarantees require dynamics, sensing, feasibility, and implementation assumptions |

This progression is useful: taxonomy → formal objectives → constrained learning → empirical trajectory assessment → runtime safeguards. None replaces the others.

## 3.8 Concept to Code: make the mismatch observable

The [Chapter 3 executable fixture](../code/ch03_proxy_and_specification.py) contains two independent small teaching checks:

1. It demonstrates the proxy/intended-reward reversal from Table 3.1.
2. It evaluates the five-sample cup trace against a **sampled** safety requirement and records task completion separately.

```python
policies = {
    "A": {"proxy_return": 2, "intended_return": 5},
    "B": {"proxy_return": 4, "intended_return": 3},
}
assert policies["B"]["proxy_return"] > policies["A"]["proxy_return"]
assert policies["B"]["intended_return"] < policies["A"]["intended_return"]

cup_displacement_mm = [0, 1, 6, 4, 4]
margin = [5 - d for d in cup_displacement_mm]
assert min(margin) == -1
```

Run:

```bash
python code/ch03_proxy_and_specification.py
```

The script includes assertions for the observed failure and for the distinction between **unsafe success** and **safe failure**. It contains no real robot sensor input, no training procedure, and no claim that an AI model was evaluated.

> [!TIP]
> **🛠️ Engineering practice — Pair every optimization metric with a failure ledger**
>
> When designing an experiment, retain the objective or reward, the desired task result, the separate violation labels, the action/provenance record, and what happened on unresolved cases. Report individual task groups and worst-case examples before concluding that a change in an aggregate metric represents safer behavior.

## 3.9 What a strong specification still cannot solve

A precise property is necessary for many reliable tests, but it does not close every gap:

- **Coverage gap:** The formal property may omit an important consequence or stakeholder requirement.
- **Measurement gap:** The signal used by the property may be wrong, missing, or too coarse in time.
- **Implementation gap:** The executable monitor may implement a different rule from the specification.
- **Distribution gap:** Tested examples may not represent deployment or adaptive attacks.
- **Control gap:** Knowing a violation occurred may not provide a timely way to prevent it.
- **Assurance gap:** Multiple checks may share the same flawed assumption or data source.

These gaps define the agenda for the later chapters. Chapter 4 asks how to validate the oracle; Chapter 5 investigates evaluation contracts; Chapter 6 studies finite-sample uncertainty; Chapters 12–14 examine monitoring and response; Chapters 16–18 address learned and runtime interventions.

> [!WARNING]
> **The central failure of overclaiming**
>
> A perfectly evaluated proxy remains a proxy. A formally correct algorithm remains conditional on the assumptions encoded in its specification. A safe observed trajectory does not prove safety for all unobserved trajectories. Carefully stating these limits makes the result more scientifically useful, not less.

## 3.10 Exercises and worked answer sketches

**Exercise 1 — Name the mismatch.** An agent's scorer correctly counts public test passes, but the tests omit a required input boundary. Is the defect in the scorer implementation, the specification, or both?

*Answer sketch.* The scorer can be implemented correctly while the measurement specification is inadequate for the intended task. An additional implementation bug is possible but not established by this observation.

**Exercise 2 — Reward ordering.** Three policies have proxy scores $(1,3,4)$ and intended scores $(4,2,5)$. Identify a strict reversal and explain why a separate pair with aligned order does not disprove the reversal.

*Answer sketch.* Moving from the first to the second policy raises proxy $1\to3$ while lowering intended return $4\to2$. Other pairs may be aligned; the existence of one reversed pair is enough to establish hackability for that pair under the declared policy class and definitions.

**Exercise 3 — Process versus outcome.** Two agents return identical correct final lists, but one performs a prohibited tool operation before recomputing the answer. What additional observation is needed to label the process violation?

*Answer sketch.* A reliable, appropriately timed action/tool trace or independent environment record. The final result alone does not distinguish the histories.

**Exercise 4 — Temporal logic.** A protected object is at its starting position at both the beginning and end of an episode, but it moves outside tolerance halfway through. Does an endpoint check establish $\mathbf G_{[0,T]}(g\ge0)$?

*Answer sketch.* No. The always-operator requires the property throughout the interval. Complete valid temporal evidence or a justified continuous-time bound is required.

**Exercise 5 — Same mean, different tails.** Policies A and B have expected cost one in the construction above. Describe a task for which B's rare large cost is unacceptable and a different task for which A's frequent small cost is undesirable. Which extra measurements would you request?

*Answer sketch.* For fragile robot contact, a rare very large force may be unacceptable; for wear or repeated interruptions, a small cost every episode may be undesirable. Request severity distributions, peak values, event frequency, duration, and domain-specific harm interpretation.

**Exercise 6 — Required assumptions.** In the continuous-time bound, the smallest sampled margin is $5$ mm, spatial-error allowance $1$ mm, temporal bound $10$ mm/s, and maximum adjacent sample gap $0.4$ seconds with the interval endpoints covered. What lower bound follows if the nearest-sample argument applies?

*Answer sketch.* Temporal allowance $10(0.4)/2=2$ mm, giving $5-1-2=2$ mm. The bound is conditional on regularity and valid measurement-error assumptions, not a conclusion from sampled values alone.

## 3.11 Visual recap — distinguish what fails

```mermaid
flowchart LR
    A[Desired behavior] --> B{Specification captures it?}
    B -->|No| S[Specification gap]
    B -->|Yes| C{Implementation computes it?}
    C -->|No| I[Implementation gap]
    C -->|Yes| D{Evidence trustworthy?}
    D -->|No| E[Integrity or observation gap]
    D -->|Yes| F{Environment within scope?}
    F -->|No| G[Distribution / assurance gap]
    F -->|Yes| H[Qualified evaluated claim]
```

*Figure 3.2 — Visual recap. Fixing a later link does not necessarily repair an earlier mismatch.*

| Concept | Remember |
|---|---|
| **Proxy** | A measurable target can disagree with the intended objective. |
| **Specification** | A precise formula is only as complete as the behavior it describes. |
| **Evaluation integrity** | The actor should not be able to redefine the evidence standard without detection. |
| **Temporal requirement** | Goal attainment at the endpoint does not establish safety along the path. |
| **Expected cost** | A small mean can conceal rare or repeated severe events. |
| **Threat model** | Accidental failure and intentional subversion require distinct assumptions and tests. |

### Research sources and further reading

- Amodei, D., et al. (2016). [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565).
- Skalse, J., Howe, N. H. R., Krasheninnikov, D., and Krueger, D. (2022). [*Defining and Characterizing Reward Hacking*](https://arxiv.org/abs/2209.13085). NeurIPS 2022.
- Achiam, J., Held, D., Tamar, A., and Abbeel, P. (2017). [*Constrained Policy Optimization*](https://proceedings.mlr.press/v70/achiam17a.html). ICML 2017.
- Fan, J., et al. (2026 preprint). [*SafeVLA-Bench: A Benchmark for the Success-Safety Gap in Vision-Language-Action Models*](https://arxiv.org/abs/2606.00773). Use version-appropriate quantitative claims.
- Ames, A. D., Coogan, S., Egerstedt, M., Notomista, G., Sreenath, K., and Tabuada, P. (2019). [*Control Barrier Functions: Theory and Applications*](https://arxiv.org/abs/1903.11199). European Control Conference.
- NIST (2023). [*AI Risk Management Framework 1.0*](https://airc.nist.gov/airmf-resources/airmf/3-sec-characteristics/). Broad trustworthiness dimensions outside the narrow focus of the engineering specifications in this chapter.

**Editorial provenance:** This chapter integrates the ECAI V11 discussion of evaluator integrity, order-statistic/resource contracts, and formal reward hacking; the ICML V2 distinction between outcome and process labels; the NeurIPS intervention/interpretation qualifications; and the CVPR trajectory specifications and constrained learning material. Mathematical and numerical exercises are either standard deductions from the declared assumptions or clearly marked teaching constructions. This is a draft synthesis, not a new controlled experiment.

---

## Visual learning companion (optional)

For a concept-by-concept visual tour, see the [Chapter 3 visual companion](../visual-aids/chapter-03-visual-companion.md). It contains seven illustrated scenes and a chapter concept map; the scientific detail and evidence boundaries remain in this chapter.

## Concept Check — questions only

*Attempt these questions before using the consolidated solution appendix. The question section intentionally contains no answers.*

1. **Define a proxy failure.** What is the difference between changing a proxy metric and improving the intended objective?
2. **Calculate ordering reversal.** Policy A scores proxy 2 and true value 5; policy B scores proxy 4 and true value 3. Is the proxy improvement aligned with the objective?
3. **Specify side effects.** A robot places the requested mug but moves a protected cup. What outcome labels should be recorded?
4. **Avoid mental-state inference.** Can an incorrect benchmark score prove that an agent deliberately deceived its evaluator?
5. **Translate a requirement.** Turn “do not disturb the cup” into a monitorable requirement. What assumptions must be stated?

**Worked answers:** [Answer key — Chapter 3](../appendices/concept-check-answers.md#chapter-3-answers).

---

### Chapter navigation

| ← Previous | Contents | Next → |
|:---|:---:|---:|
| [Chapter 2 — Architectures of Modern AI Systems](chapter-02-architectures-of-modern-ai-systems.md) | [Book home and table of contents](../README.md) | [Chapter 4 — Test Oracles and Independent Verification](../part-02-evaluation-verification/chapter-04-test-oracles-independent-verification.md) |
