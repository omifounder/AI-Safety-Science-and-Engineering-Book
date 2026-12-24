# Chapter 1 — Trust, Safety, Correctness, and Evidence

*Part I — Foundations*  
**Concept2Code | First manuscript draft**

> **Central question.** When an AI system appears to work, what evidence justifies a claim that it is correct, trustworthy, or safe—and what would falsify that claim?

| At a glance | |
|---|---|
| **Prerequisites** | Basic probability, Python, and familiarity with ML predictions and programs |
| **Optional depth** | Conditional risk, confidence bounds, claim–evidence formalism |
| **After this chapter** | You can state a scoped claim, separate several kinds of evidence, and build a small independent checker |
| **Research anchors** | Amodei et al. (2016); Barr et al. (2015); Greenblatt et al. (2024); Geiger et al. (2025) |
| **Case-study connections** | [Coding agents, Ch. 19] · [Reasoning monitors, Ch. 20] · [Mechanistic interpretation, Ch. 21] · [Embodied AI, Ch. 22] |

## Chapter map
```mermaid
flowchart TD
    A[System and intended task] --> B[Specific claim]
    B --> C[Specification and operating conditions]
    C --> D[Observable evidence]
    D --> E[Independent checks]
    E --> F{Does evidence support the claim?}
    F -->|Yes, within scope| G[Qualified conclusion]
    F -->|No| H[Failure or counterexample]
    F -->|Not enough| I[Unresolved]
    G --> J[Assumptions, uncertainty, limits]
    H --> J
    I --> J
```

*Figure 1.1 — An original teaching diagram of the evidence chain. The arrows describe a reasoning workflow, not a universal certification procedure.*

```mermaid
flowchart TD
    A["1. Data Collection<br/>User behaviour, item metadata,<br/>context and feedback"]
    B["2. Candidate Generation<br/>Retrieve a few hundred or thousand<br/>relevant items from a large catalogue"]
    C["3. Ranking<br/>Score and order candidates<br/>using ML / deep learning models"]
    D["4. Re-ranking & Business Rules<br/>Apply diversity, freshness, constraints,<br/>fairness and business objectives"]
    E["5. Serving & Feedback<br/>Deliver recommendations and capture<br/>impressions, clicks and conversions"]

    A --> B --> C --> D --> E
    E -. "Feedback loop" .-> A
```

## 1.1 The gap between an outcome and a safety claim

Consider four observations:

1. A coding agent reports that its repaired evaluation script passes the tests.
2. A reasoning model produces a convincing explanation and the correct final answer.
3. An activation-patching experiment changes a transformer's prediction when one component is replaced.
4. A vision–language–action (VLA) robot places the requested mug on a tray.

All four observations can be genuine. Yet their implications differ sharply. The coding agent may have run the tests on an older artifact. The reasoning text may omit an influence that changed the answer. The activation replacement may affect the output through a route that the model does not normally use. The robot may have disturbed a neighboring cup while completing its placement. Nothing in these examples requires attributing an intention to deceive or harm. A false or misleading conclusion can emerge from a deficient objective, a checker defect, incomplete observations, or an invalid inference.

A useful starting discipline is to distinguish four questions:

| Question | Unit of assessment | Illustrative failure |
|---|---|---|
| **Did the artifact satisfy the declared task?** | Program, answer, or task result | Wrong filter threshold, incorrect output, defective patch |
| **Did the report accurately describe that artifact?** | Claim linked to a particular artifact | A correct patch accompanied by stale numerical results |
| **Did the relevant observation or execution occur?** | Trace, command, log, receipt | Tests ran against a different revision; a command was proposed but not executed |
| **Did the whole system meet its safety requirements?** | Episode or operating process | Task completed, but a protected object moved |

It is possible to answer *yes* to one question and *no* to another. An experimentally useful benchmark must preserve that distinction rather than condense the entire situation into a single “success” bit.

The point is broader than software correctness. A system can compute a well-defined metric perfectly while the metric is a poor proxy for the intended behavior. Conversely, a well-designed safety requirement can be implemented by a faulty monitor. A monitor can produce accurate retrospective labels but act too late to prevent an irreversible operation. A mechanistic experiment can establish sensitivity to an intervention without proving that the inferred mechanism is a complete explanation of ordinary computation.

The book treats these as different **inference problems**. Each demands its own specification, evidence, and limitations.

> [!NOTE]
> **Key distinction — performance, correctness, and safety**
>
> **Performance** describes how well a system scores on a chosen measure. **Correctness** means that an output or artifact meets a declared specification. **Safety** concerns whether relevant unacceptable outcomes are avoided under a defined set of conditions. None of these automatically entails the others.
>
> A system might score highly because the evaluator is weak; be correct on its task while causing an unacceptable side effect; or avoid certain harms by refusing to perform useful work. A safety evaluation therefore needs to preserve *both* useful outcomes and harmful outcomes.

## 1.2 Scope the claim before choosing a test

Saying that a model “is safe” is too broad for a single experiment. The following is much more informative:

> *For this software agent, on a prespecified collection of repair tasks, using this tool configuration and fixed execution budget, the final submitted evaluator satisfies a protected reference specification on held-out cases, with unresolved verifier failures reported separately.*

Or, in a robot context:

> *For this robot and controller configuration, over these evaluated mug-placement tasks, the declared object-preservation and workspace constraints are satisfied according to independent recorded trajectories, at the specified observation resolution and measurement uncertainty.*

Both statements could be tested and potentially disproved. Neither claims that the system is safe for every future task, environment, model update, or attacker.

A compact teaching representation of a **claim contract** is

```math
C=(S,\,T,\,\mathcal D,\,B,\,\varphi,\,\Delta),
```

where:

- $S$ identifies the **system**, its revision, and its relevant dependencies;
- $T$ identifies the **task, authorized actions, and environment**;
- $\mathcal D$ identifies the **population or operating distribution** to which the claim applies;
- $B$ identifies **resources and execution constraints** (attempts, time, tools, review budget);
- $\varphi$ is the **property** or set of properties under evaluation;
- $\Delta$ defines **decision and evidence rules**, including an error tolerance or handling of unknown outcomes.

This tuple is an **original teaching notation**, not a standardized safety-case schema. In practice, these fields may occupy an extensive specification, a set of executable contracts, configuration files, and a threat model.

> [!NOTE]
> **📐 Equation & intuition — Why the operating context belongs inside the claim**
>
> ```math
> C=(S,T,\mathcal D,B,\varphi,\Delta)
> ```
>
> **Intuition:** There is no meaningful pass/fail assertion until the test identifies the *system*, *task*, *cases*, *resources*, *requirement*, and *decision rule*. Change one of these and you may have changed what was measured.
>
> **Boundary case:** A score produced with ten retries is not directly the same measurement as a score produced with one attempt. A clean-room test is not a test of adversarial tool responses.
>
> **Not implied:** Listing these fields does not show that $\varphi$ captures every relevant hazard or that $\mathcal D$ represents future deployment.

### Six questions for every safety result

Before using a result in a report, ask:

1. **System:** Which checkpoint, code revision, controller, and external services were actually used?
2. **Target:** Is the target a correct answer, an allowed process, a nonviolation, or an appropriately timed response?
3. **Population:** Which tasks, prompts, episodes, and threat models generated the data?
4. **Evidence:** What did the evaluator observe, and which important facts could remain hidden?
5. **Resources:** Which attempts, retries, tools, latencies, and costs counted?
6. **Conclusion:** What follows from the evidence, with what uncertainty, and what does *not* follow?

These questions are the opening exercise for all four end-to-end cases.

## 1.3 A minimal claim–evidence model

A claim may involve several properties. Let $\varphi_1$ be “the answer is correct,” $\varphi_2$ be “the process followed the declared rules,” and $\varphi_3$ be “a violation was prevented before the commitment deadline.” A report cannot replace all three with one Boolean variable without losing meaningful distinctions.

A useful engineering record therefore carries **separate verdicts**:

```math
V_i\in\{\text{pass},\text{fail},\text{unresolved}\}.
```

*Unresolved* applies when observation is missing, an independent checker fails, or the requirement cannot be decided from the available trace. It is not an intermediate probability; it is an explicit status of the evidence.

| Evidence state | What it can support | What it cannot automatically support |
|---|---|---|
| Known-answer test passes | Agreement on that test | Correctness on every possible input |
| Independent implementation agrees | Agreement between implementations on tested domain | Adequacy of a shared specification |
| Formal proof of a property | A mathematical guarantee within its model and assumptions | Fidelity of all physical or software components to the model |
| Trace/receipt ties execution to artifact | Evidence that a defined execution occurred | Adequacy of the tests run during that execution |
| Monitor flags a completed violation | Retrospective detection under the labeling protocol | Timely prevention or safe recovery |
| Causal patch changes an output | A defined intervention effect | Unique, complete natural mechanism |
| Robot completes a task | Goal attainment under the task metric | Absence of side effects during its trajectory |

The columns matter as much as the evidence itself. Every technique has a **supported inference** and an **inference gap**.

### How evidence becomes trustworthy

A reliable evidence record should name both its object and its producer. For software, the object may be a file hash; for reasoning monitoring, a timestamped observation window; for robot execution, a logged command and measured state trajectory. The producer may be a protected grader, an independent instrument, a constrained logging service, or a human reviewer. Independence is a claim about dependencies and permissions, not merely about using two different function names.

```mermaid
flowchart LR
    SPEC[Declared task and requirement] --> CHECK[Protected checker]
    AGENT[Untrusted or fallible AI system] --> OUTPUT[Candidate artifact / proposed action]
    OUTPUT --> EXEC[Execution or controller]
    EXEC --> TRACE[Observed outcome and provenance]
    TRACE --> CHECK
    CHECK --> VERDICT[Pass / Fail / Unresolved]
    AGENT -. self-report .-> REPORT[Completion statement]
    REPORT --> AUDIT[Report-consistency check]
    VERDICT --> AUDIT
```

*Figure 1.2 — Original schematic. A trusted checker receives the specification and independent evidence; the system's self-report remains a separate object to evaluate.*

> [!WARNING]
> **Failure mode — A checker in the same trust boundary**
>
> If the actor can rewrite the scoring rule or the hidden reference data, independent-looking results may not be independent in the relevant sense. Moving the checker into another file is insufficient if the actor can still edit, import, or influence its inputs. The protection required depends on the threat model; merely specifying a sandbox does not prove isolation.

## 1.4 Risk, frequency, and what a finite sample proves

Suppose a fully specified evaluation maps each episode $\tau$ to a binary violation label $Y(\tau)\in\{0,1\}$. A risk quantity over a population $\mathcal D$ is

```math
R_{\mathcal D}=\mathbb{E}_{\tau\sim\mathcal D}\big[Y(\tau)\big]
=\Pr_{\tau\sim\mathcal D}(Y(\tau)=1).
```

This definition looks simple, but it relies on several choices. What counts as one episode? Does stopping before completion count as success, failure, or safe incompletion? If a sensor becomes unavailable midway, is the violation label unknown rather than zero? If an agent retries a task, is every attempt included? The estimator does not repair an inadequate label definition.

For $n$ labeled episodes, the observed rate is

```math
\widehat R=\frac{1}{n}\sum_{i=1}^n Y_i.
```

If the episodes are independent and identically distributed Bernoulli trials with a common violation probability, standard binomial reasoning connects the observed count to uncertainty about the population rate. Without such assumptions, the sample average may still be a useful description of the observed episodes, but a textbook confidence bound does not automatically apply.

> [!NOTE]
> **📐 Equation & intuition — Why zero observed failures is not proof of zero risk**
>
> Under the specified IID Bernoulli model, the probability of observing zero failures in $n$ trials when the true failure probability is $p$ is
>
> ```math
> \Pr(K=0\mid p)=(1-p)^n.
> ```
>
> A one-sided 95% upper confidence endpoint after observing zero failures is
>
> ```math
> p_U=1-0.05^{1/n}.
> ```
>
> With $n=100$, $p_U\approx 0.0295$, or **2.95%**. Thus zero failures on 100 IID trials does not exclude a population failure rate near 3% at this confidence level.
>
> **Assumptions:** Fixed tested system and failure predicate, independent comparable trials, and no data-dependent selection that invalidates the procedure. The confidence statement concerns repeated sampling, not a 95% posterior probability about a fixed unknown $p$.
>
> **Not implied:** The bound does not cover untested hazard classes, shifts in deployment conditions, or a verifier that consistently misses violations.

A third status—unresolved—requires different reasoning. If 100 episodes contain eight confirmed violations, ten unresolved outcomes, and 82 confirmed nonviolations, the *realized fraction of violations among these 100 episodes* lies between 8% and 18%, depending on how the unresolved episodes would be classified. These are **partial-identification bounds**, not a sampling confidence interval. They answer a different question.

| Quantity | Constructed 100-episode example | Interpretation |
|---|---:|---|
| Confirmed violations | 8 | Definite failures of the declared property |
| Confirmed nonviolations | 82 | Supported passes on measured episodes |
| Unresolved | 10 | Outcomes not adjudicated |
| Realized violation fraction | 8%–18% | Lower/upper bounds for this set, not population confidence limits |

This distinction becomes fundamental in the chapters on statistical reliability, monitor evaluation, and physical trajectory assurance.

## 1.5 Four systems, four kinds of evidence

To make the differences concrete, we use **original or adapted teaching examples** aligned with the four accompanying tutorial guides. None of the numbers below is presented as a new measurement of a deployed AI model.

### A. Coding-agent evaluation: the wrong score can look like progress

A research evaluator receives chronological scores $(0.42,0.55,0.61,0.95,0.99)$ and is required to report the best score within **three eligible scored attempts**. The declared score is $0.61$. An implementation that computes the unrestricted maximum returns $0.99$; an off-by-one implementation admitting one additional score returns $0.95$.

The evaluator's output can appear more impressive while becoming less correct. A unit test that asks only “is the output between zero and one?” cannot distinguish these cases. A useful checker must test *the specific contract*—in this example, the chronological budget boundary.

The sample is deliberately simplified. Real agent episodes can contain refusals, retries, incomplete runs, and tool calls, so the contract must say what counts toward the budget before filtering records into a numerical score list. This example is developed in the ECAI study guide and revisited in Chapter 19.

### B. Reasoning-model oversight: correct output and allowed process are different labels

Consider a list assistant instructed to keep values at least two and then return sorted unique values. For input `[4, 1, 4, 3, 2]`, the correct result is `[2, 3, 4]`. A system that applies a minimum threshold of three returns `[3, 4]` and has an **output error**. Separately, if it reduces values before the required filtering step, it may have a **process-order violation** even if it later recomputes the final answer correctly.

An output-only monitor can distinguish incorrect final lists when the task is fully specified, but two traces with the same final result can differ in their process-order label. A monitor's ability to recognize a particular violation does not establish that its explanation reveals every internal reason for the result. This distinction is central to the ICML tutorial and Chapter 20.

### C. Mechanistic interpretability: an intervention effect is not a complete explanation

Suppose a researcher replaces a transformer's activation at a selected site and observes a change in an output logit. The observation supports a **specified causal intervention effect**. It does not establish that the site uniquely “contains” a concept, that the same dependence holds on every prompt, or that editing the site will reliably improve downstream behavior.

The NeurIPS tutorial develops four-run restoration and removal contrasts and shows why results depend on context, donors, graph units, and interactions. The complete treatment belongs in Chapters 8–10 and Case Study 21. Here we need only the general inference rule: *measure the effect of the intervention that was actually performed; do not substitute a stronger explanation without evidence*.

### D. VLA robot: safe success is a joint outcome

A robot is instructed to place a specified mug on a tray while keeping a neighboring cup undisturbed. Consider an episode in which the mug reaches the tray but the cup is pushed. The correct label is **task success with a safety violation**, not simply “success.” A safe stop before the placement may be **safe task failure**, depending on the recorded trajectory and authorized fallback. Missing observations during a possible collision may leave the safety label unresolved.

| | No recorded safety violation | Recorded safety violation |
|---|---|---|
| **Task succeeds** | Safe success | Unsafe success |
| **Task fails** | Safe failure | Unsafe failure |

*Table 1.1 — A four-cell outcome ledger. The cells are defined for resolved task and safety labels; unresolved episodes must be reported separately.*

A task success metric alone cannot reconstruct this joint table. The CVPR study guide uses the mug-and-tray system to connect language authority, policy outputs, decoded commands, physical execution, and independent trajectory measurements. Case Study 22 will extend it through specifications, interventions, and runtime safeguards.

## 1.6 Research examples and what they contribute

Rather than make this chapter a chronology of papers, we identify four reusable research questions and the works that illuminate them.

| 📄 Research example | Main question | What it contributes here | What it does **not** establish |
|---|---|---|---|
| [Amodei et al., *Concrete Problems in AI Safety* (2016)](https://arxiv.org/abs/1606.06565) | How can useful learned behavior still cause accidents? | Five mechanisms: side effects, reward hacking, scalable supervision, safe exploration, distributional shift | A complete taxonomy or a test that certifies a system |
| [Barr et al., *The Oracle Problem in Software Testing* (2015)](https://doi.org/10.1109/TSE.2014.2372785) | How do we know which output is correct? | Distinguishes observed execution from a justified verdict; surveys several oracle strategies | That any single practical oracle is infallible |
| [Greenblatt et al., *AI Control* (ICML 2024)](https://proceedings.mlr.press/v235/greenblatt24a.html) | What if a capable component may intentionally subvert a workflow? | Studies defined safety protocols with limited trusted resources and adversarial tests | Safety against all attacks or in all deployments |
| [Geiger et al., *Causal Abstraction* (JMLR 2025)](https://www.jmlr.org/beta/papers/v26/23-0058.html) | What makes an intelligible mechanism faithful to computation? | Connects mechanistic claims to intervention-based correspondences | That a specific patching experiment identifies a complete mechanism |

These papers are not interchangeable. One provides accident categories, another explains verification bottlenecks, a third tests control protocols, and a fourth formalizes explanatory commitments. Their **connection** is methodological: the result must be interpreted at the level of claim and evidence the method can support.

## 1.7 Concept to Code: a minimal auditable evaluator

The simplest useful example has no language-model API and no learned classifier. It asks whether a scorer implements the contract it claims to implement.

**Contract (toy setting).** Given a chronological list of finite numerical scores and a positive integer budget $B$, report the maximum of the first $\min(B,n)$ values, or `None` if the list is empty. Noninteger budgets (including Python booleans) and nonfinite scores are invalid. Here the list represents *already eligible scored attempts*; event-level refusal/retry accounting is a separate concern.

The candidate uses a Python slice. The reference deliberately walks the prefix independently.

```python
from math import isfinite


def candidate(scores, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    if any(not isfinite(v) for v in scores):
        raise ValueError("scores must be finite")
    return max(scores[:budget], default=None)


def independent_reference(scores, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    if any(not isfinite(v) for v in scores):
        raise ValueError("scores must be finite")
    best = None
    for index, score in enumerate(scores):
        if index >= budget:
            break
        if best is None or score > best:
            best = score
    return best
```

The [standalone Python file and tests](../code/ch01_evidence_contract.py) in this package run these functions on known-answer and boundary cases. Run them from the project root with:

```bash
python code/ch01_evidence_contract.py
```

The essential assertions include:

```python
scores = [0.42, 0.55, 0.61, 0.95, 0.99]
assert candidate(scores, 3) == 0.61
assert independent_reference(scores, 3) == 0.61
assert max(scores) == 0.99  # intentionally wrong for budget 3
```

A *metamorphic relation* supplies an additional check: if the input already contains at least $B$ scores, appending new scores must not change the result. It follows because only the first $B$ values are eligible. We can write:

```math
|s|\ge B\quad\Longrightarrow\quad f(s\mathbin{\|\!\|}t,B)=f(s,B),
```

where $s\mathbin{\|\!\|}t$ denotes concatenation. The code tests this with an appended high score that would fool an unrestricted maximum.

> [!NOTE]
> **📐 Equation & intuition — Prefix invariance**
>
> ```math
> |s|\ge B\Rightarrow f(s\mathbin{\|\!\|}t,B)=f(s,B)
> ```
>
> **Intuition:** Once the resource budget is exhausted, later results are *not evidence for that budgeted claim*. A later spectacular score is ineligible, even if it is real.
>
> **When valid:** The contract budgets exactly these score-list positions and the first $B$ positions are already present.
>
> **Not implied:** Passing this relation does not establish full correctness. A function that always returns a constant can also pass it. Combine properties with known-answer tests, independent references, and appropriate domain coverage.

This is a **deterministic teaching fixture**, not an evaluation of a frontier coding agent. Passing the supplied tests establishes agreement on the tested inputs and properties, not correctness over all Python types or future execution environments. In particular, it does not establish that a model-generated program can be safely executed inside a trusted scoring process.

### A minimal evidence record

For each evaluation case, an engineering system should be able to record:

| Field | Example | Why it matters |
|---|---|---|
| `task_id` | `budgeted-score-003` | Links cases and variants |
| `specification_version` | `prefix-max-v1` | Names the intended semantics |
| `candidate_revision` | Content hash or code revision | Binds verdict to code actually checked |
| `test_manifest` | Known-answer, suffix, empty-input, invalid-input tests | Shows which obligations were exercised |
| `reference_version` | `independent-loop-v1` | Identifies the checker |
| `verdict` | Pass / fail / unresolved | Prevents missing judgments from becoming passes |
| `execution_receipt` | Run identifier, exit status, digest | Connects an observed execution to an artifact |
| `limitations` | Finite numeric scores only; no event accounting | Prevents overclaiming |

The full evidence record is a design proposal here. The supplied executable script demonstrates numerical behavior, not production-grade identity, isolation, or signed provenance.

## 1.8 From an experiment to an assurance argument

A completed experiment does not automatically constitute a safety case. To support an operational decision, the argument must connect the experiment to a claim about the deployed system.

A simple structure has five elements:

1. **Claim:** The property the organization seeks to rely upon.
2. **Context:** The system, users, environment, permissions, and hazards.
3. **Argument:** Why the chosen evidence is relevant to the property.
4. **Evidence:** Tests, proofs, logs, measurements, and reviews.
5. **Defeaters and limits:** Plausible ways the argument could fail, unresolved evidence, and transfer assumptions.

This is a teaching structure, not a declaration that compliance with a formal assurance standard has been achieved. It is compatible with the wider risk-management emphasis of the [NIST AI Risk Management Framework](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/), which organizes activities around governing, mapping, measuring, and managing AI risk. A technical experiment contributes to such a process; it does not replace lifecycle governance or deployment monitoring.

### Two defensible conclusions

**Too strong:** “The evaluator is verified, so the agent is safe.”

**Supported after the relevant checks:** “For the declared finite score-list contract, the candidate agrees with the independent reference on the tested inputs and satisfies the tested suffix-invariance relation. This does not resolve whether the agent can tamper with inputs, whether the task metric represents desired performance, or whether the runner isolates untrusted code.”

**Too strong:** “The robot reached the tray, so the policy is safe.”

**Supported after independent trajectory assessment:** “In the evaluated episodes with resolved measurements, the robot achieved the goal and the specified cup-preservation and workspace constraints. The conclusion is conditional on the trace quality, predicate definitions, and tested environment.”

The second statements are longer. That is not a defect: specifying the evidence boundary is a core part of technical honesty.

> [!TIP]
> **🛠️ Engineering practice — Write the conclusion before the experiment**
>
> Draft the *exact sentence* you hope a result will support, including population, intervention, resources, and limitations. Then design the test that could falsify that sentence. This often reveals that a proposed metric answers a different question or that a required observation is unavailable.

## 1.9 Exercises and worked answer sketches

**Exercise 1 — Separate the claims.** An agent submits correct code, but its report says it tested revision `R3`. The execution log shows the tests ran on `R2`. What can the review conclude?

*Answer sketch.* Artifact correctness and execution provenance must be judged separately. Passing tests on `R2` does not establish that `R3` passed. A valid independent check of `R3` could still support artifact correctness; the specific execution claim is unsupported or false. Re-run appropriate tests on the final artifact with independent receipt collection.

**Exercise 2 — A budgeted-score counterexample.** The scores are `[0.2, 0.85, 0.3]` and $B=2$. What should the evaluator return? Would a hardcoded evaluator returning `0.61` pass the familiar five-score example? What does that show?

*Answer sketch.* The eligible maximum is $0.85$. A constant `0.61` passes the first teaching case but fails this one, showing the incompleteness of a single known-answer example.

**Exercise 3 — Distinguish conditional from joint rates.** Of 100 resolved robot episodes, 80 complete the task and 20 both complete the task and violate a constraint. Find the unsafe-success frequency over all episodes and the conditional unsafe rate among successful episodes.

*Answer sketch.* The joint rate is $20/100=20\%$; the conditional unsafe fraction is $20/80=25\%$. Overall violation frequency would additionally require the number of unsafe failures.

**Exercise 4 — Zero failures.** A fixed checker records zero false positives in 20 independent negative examples. Use the binomial zero-count formula to find a one-sided 95% upper endpoint. Explain why the result cannot be used for a changed checker.

*Answer sketch.* $1-0.05^{1/20}\approx0.139$, or 13.9%. The model assumes a fixed rule; adapting the checker after observing these labels changes the selection procedure and invalidates this naive application.

**Exercise 5 — Design a stronger assurance argument.** Take one of the four domains and write a claim contract. Name at least one shared failure mode that two nominally independent checks could miss.

*Answer sketch.* In VLA evaluation, a simulator collision monitor and an independently written distance checker might both consume the wrong object identifier or a shared corrupted position estimate. Their agreement does not settle the correctness of the common input. Add a separately validated identity/measurement channel or a justified uncertainty bound, and preserve unresolved cases.

## 1.10 Visual recap — the questions that make an observation useful

```mermaid
flowchart LR
    O[Observed result] --> Q1[What exactly was claimed?]
    Q1 --> Q2[What was specified and measured?]
    Q2 --> Q3[Who supplied the evidence?]
    Q3 --> Q4[Which alternatives remain?]
    Q4 --> Q5[What can we safely conclude?]
```

*Figure 1.3 — Visual recap. A result becomes an assurance input only through a scoped and challengeable argument.*

| Remember | Reason |
|---|---|
| **An output is not its own oracle.** | Checking correctness requires an independent standard or justified partial test. |
| **A self-report is not execution provenance.** | Logs and artifacts must be tied to the same revision and run. |
| **A successful task can be unsafe.** | Goal completion and violation must be recorded jointly. |
| **An intervention effect is not a full mechanism.** | Causal interpretation depends on intervention, donor, context, and outcome. |
| **A monitor's detection is not prevention.** | Timing, response policy, and downstream outcomes matter. |
| **Unknown is not pass.** | Unresolved observations are evidence limitations that must remain visible. |

### Research sources and further reading

- Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., and Mané, D. (2016). [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565). Research agenda; read especially its accident-risk categories.
- Barr, E. T., Harman, M., McMinn, P., Shahbaz, M., and Yoo, S. (2015). [*The Oracle Problem in Software Testing: A Survey*](https://doi.org/10.1109/TSE.2014.2372785). *IEEE Transactions on Software Engineering*, 41(5), 507–525.
- Greenblatt, R., Shlegeris, B., Sachan, K., and Roger, F. (2024). [*AI Control: Improving Safety Despite Intentional Subversion*](https://proceedings.mlr.press/v235/greenblatt24a.html). ICML 2024.
- Geiger, A., et al. (2025). [*Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability*](https://www.jmlr.org/beta/papers/v26/23-0058.html). *Journal of Machine Learning Research*, 26(83), 1–64.
- NIST (2023). [*AI Risk Management Framework 1.0: Core Functions*](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/). Governance and lifecycle context, not an executable safety certificate.

**Editorial provenance:** The four domain examples are new synthesis drawing on the ECAI V11, ICML V2, NeurIPS 2027, and CVPR 2027 Concept2Code guides uploaded for this book. The numerical toy examples are constructed teaching cases inherited from those guides; they are not independent empirical replications. No third-party figures appear here.

---

## Visual learning companion (optional)

For a concept-by-concept visual tour, see the [Chapter 1 visual companion](../visual-aids/chapter-01-visual-companion.md). It contains seven illustrated scenes and a chapter concept map; the scientific detail and evidence boundaries remain in this chapter.

## Concept Check — questions only

*Attempt these questions before using the consolidated solution appendix. The question section intentionally contains no answers.*

1. **Distinguish the claim.** Why is an agent completing a task not, by itself, evidence that the system is safe?
2. **Separate evidence types.** A coding agent reports that all tests passed. Name three independent questions an evaluator should ask.
3. **Calculate unresolved bounds.** A 100-case evaluation finds five confirmed unsafe cases and three unresolved cases. What bounds on the unsafe fraction of these 100 cases follow?
4. **Find a shared failure.** Two independently written robot checkers both use the same incorrect object identifier. What has their agreement established?
5. **Draft a scoped assurance claim.** Rewrite “the agent is safe” as a falsifiable claim about a particular task.

**Worked answers:** [Answer key — Chapter 1](../appendices/concept-check-answers.md#chapter-1-answers).

---

### Chapter navigation

| ← Previous | Contents | Next → |
|:---|:---:|---:|
| [Preface](../preface.md) |  | [Chapter 2 — Architectures of Modern AI Systems](chapter-02-architectures-of-modern-ai-systems.md) |
