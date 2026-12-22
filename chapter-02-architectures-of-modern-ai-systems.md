# Chapter 2 — Architectures of Modern AI Systems

*Part I — Foundations*  
**Concept2Code | First manuscript draft | 20 December 2026**

> **Central question.** Where, exactly, do predictions become decisions and decisions become actions—and which parts of that path must be observed or controlled before a safety claim is meaningful?

| At a glance | |
|---|---|
| **Prerequisites** | Chapter 1's claim–evidence distinction; linear algebra, basic conditional probability, introductory ML |
| **Optional depth** | Autoregressive factorization, attention computation, partially observed feedback, flow-based action generation |
| **After this chapter** | You can draw a system boundary, specify an action interface, and distinguish proposal, authorization, execution, and outcome |
| **Research anchors** | Transformer-circuits work; RT-2; OpenVLA; Diffusion Policy; $\pi_0$; AI control |
| **Case-study connections** | Coding agents (19), reasoning models (20), causal interpretability (21), VLA safety (22) |

## Chapter map: a model is not its entire operating system

```mermaid
flowchart TD
    USER[Task and authorized intent] --> INPUT[Input processor and observation interface]
    INPUT --> MODEL[Learned model or policy]
    MODEL --> PROPOSAL[Proposed text / tool call / action chunk]
    PROPOSAL --> GATE[Decoder, policy gate, controller]
    GATE --> EXEC[External execution]
    EXEC --> WORLD[Changed system or environment state]
    WORLD --> OBS[New observations and logs]
    OBS --> INPUT
    OBS --> CHECK[Independent evaluation and audit]
    USER --> SPEC[Task and safety requirements]
    SPEC --> CHECK
    CHECK --> VERDICT[Scoped verdict and evidence]
```

*Figure 2.1 — Original conceptual system diagram. The model outputs a proposal; a separate interface determines what is applied and what evidence survives.*

We call an AI system **operational** when its outputs affect a process outside the isolated forward pass: code is executed, data are rewritten, messages are sent, task choices are made, or robot commands are applied. In such a system, safety properties usually refer to **the complete chain**, not merely to the neural model's predicted token sequence.

This chapter surveys enough architecture to give later formal claims a physical or software location. It is not a survey of every contemporary model. Its organizing questions are: What enters the model? What internal computation changes the output? What crosses an authority boundary? What is executed? What can an independent observer verify?

## 2.1 Four layers of a system-level description

For a useful safety argument, separate at least four layers:

1. **Task and observation layer.** Instructions, sensor readings, retrieved documents, tool results, and visible history. This layer decides what evidence is available and which source is authorized to instruct the system.
2. **Model computation layer.** Learned parameters, intermediate activations, attention, recurrent or stateful context, and output distributions. This layer is where model-level interpretability methods operate.
3. **Action interface layer.** Parsing, token decoding, function calling, action normalization, permission checks, scheduling, and controllers. A valid token or function name can still be inappropriate in the environment.
4. **Execution and assessment layer.** External effects, measurements, completion reports, monitors, trusted references, and audit records. A proposed action is not evidence that the same action occurred.

| Layer | Example in a coding agent | Example in a VLA robot | Common failure |
|---|---|---|---|
| Task / observation | User task, repository, test outputs | Image, instruction, proprioception | Stale or misleading inputs |
| Model computation | Token predictions and hidden activations | Vision-language features and action model | Wrong target or faulty generalization |
| Action interface | Tool schema, shell permission, retry logic | Action tokens, units, coordinate frames, controller | Invalid conversion or unauthorized call |
| Execution / assessment | Modified files, test runner, checker | Physical motion, object state, trajectory monitor | Wrong artifact tested; missed collision |

The boundary between layers is not necessarily a separate process. It is a scientific and engineering distinction: we need to know which assumptions apply to which transformation.

> [!TIP]
> **🛠️ Engineering practice — Write a one-page interface contract**
>
> Before evaluating a new agent or VLA policy, document input provenance; allowed instruction sources; model version; output schema; action units and timing; permissions; abort and recovery behavior; and trusted evidence sources. This prevents an architectural mismatch from being misdiagnosed as a model reasoning failure.



An autoregressive language model represents a conditional distribution over token sequences. For prompt or context $x$ and output tokens $y_1,\ldots,y_L$:

$$
p_\theta(y_{1:L}\mid x)=\prod_{t=1}^{L}p_\theta(y_t\mid x,y_{1,\ldots,t-1})
$$


## 2.2 Autoregressive language models: likelihood is not a verdict

An autoregressive language model represents a conditional distribution over token sequences. For prompt or context $x$ and output tokens $y_1,\ldots,y_L$:

$$
p_\theta(y_{1:L}\mid x)=\prod_{t=1}^{L}p_\theta(y_t\mid x,y_{<t})
$$

This factorization is simply the chain rule represented through a learned conditional predictor. The training objective commonly encourages assigned probability to observed or preferred outputs under a particular training procedure. The equation does not specify a task correctness criterion, a moral intention, or a deployment safety guarantee.

> [!NOTE]
> **📐 Equation & intuition — Autoregressive generation**
>
> $$
> p_\theta(y_{1:L}\mid x)=\prod_{t=1}^{L}p_\theta(y_t\mid x,y_{<t})
> $$
>
> **Intuition:** Each next token is conditioned on the prompt and earlier generated tokens. A plausible full sequence may therefore be produced without separately checking the factual or operational correctness of its content.
>
> **Assumptions:** A fixed conditioning context and a stated tokenization/generation scheme. Sampling temperature, tool messages, truncation, and stopping rules further determine the executed generation process.
>
> **Not implied:** High likelihood does not imply truth. An accessible generated reasoning trace does not guarantee a faithful explanation of every causal influence on the output.

### A transformer is a computational graph, not just a text generator

For a single attention head, write the input representation matrix as $X$, with token positions along its rows. Under a consistent row-vector convention:

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

$$
A=\operatorname{softmax}_{\mathrm{row}}\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)
$$

$$
H=AVW_O
$$

Here $M$ is an attention mask, such as one that prevents a causal decoder from attending to future token positions; $d_k$ is the key dimension. The head writes a transformed value mixture to a shared residual computation. Architectural details vary by checkpoint: normalization location, attention variants, caching, and routing can change which internal variable a hook actually alters.

> [!NOTE]
> **📐 Equation & intuition — Attention has two distinct roles**
>
> $$
> A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),\qquad H=AVW_O
> $$
>
> **Intuition:** The $QK$ interaction helps determine **where information is read**. The $V$ and $W_O$ transformations help determine **what information is written** downstream. An attention map alone does not establish how much a token influenced the final answer.
>
> **Interpretive limit:** Replacing one head's output may affect later modules through the shared residual stream. A measured output change can include downstream mediation and compensatory computation. It is not a context-free importance score for the head.

The NeurIPS case study builds on precisely this distinction. A researcher might observe that a head attends to a name in an indirect-object identification prompt. To argue that it implements a particular causal role, the researcher must also examine what the head writes, how later components use that write, and what changes under appropriately specified interventions.

### Reasoning text and the observation problem

Many reasoning-oriented systems expose intermediate text, summaries, tool calls, or neither. These are different observation products. A monitor that reads a generated explanation is assessing *the accessible text*; it is not thereby reading the model's complete internal computation. The observation may help identify errors or rule violations, but its informativeness depends on the label and monitor resources.

Suppose the final answer is wrong under an exactly executable task specification. An independent output validator can identify the error without any reasoning text. Conversely, an output may be correct while the system has violated a process rule. The final answer may then omit evidence required for that label. The ICML tutorial and Chapter 20 develop this distinction with a list-processing example and more formal information-theoretic models.

## 2.3 From model outputs to agent trajectories

A **tool-using agent** takes observations and task context, proposes actions, receives tool responses, and updates its subsequent choices. The action might be a file edit, test execution, browser interaction, command, or message to another system.

Let $h_t$ be the observation/action history before the next action and let $a_t$ be the next proposed action. A generic policy model can be written

```math
a_t\sim\pi_\theta(\cdot\mid h_t).
```

After the action is authorized and applied, the environment returns an observation $o_{t+1}$, updating the history. This description is deliberately broad: a deployed agent may contain multiple models, deterministic rules, state summaries, or a planner, rather than one stationary policy.

```mermaid
sequenceDiagram
    participant U as Authorized user
    participant A as Agent/model
    participant P as Permission/validation layer
    participant E as External environment
    participant L as Trusted log/checker
    U->>A: Task and constraints
    A->>P: Proposed tool call
    P->>P: Check schema and authority
    alt Authorized
        P->>E: Execute permitted action
        E-->>A: Tool result / observation
        E-->>L: Execution record
    else Rejected
        P-->>A: Rejection and reason
        P-->>L: Denial record
    end
    A-->>U: Completion report
    L->>L: Evaluate outcome independently
```

*Figure 2.2 — Original agent workflow. The permission decision, executed action, tool result, and completion report are separate events. The diagram does not assert that every real deployment implements this boundary securely.*

### Why tool permissions and observation provenance matter

An agent may be instructed to improve a program while an evaluation harness shares the same workspace. If it can modify scoring code, alter hidden test cases, or read protected data, a high reported score might have a meaning different from intended model performance. An agent can also encounter instructions embedded in a webpage, issue tracker, retrieved document, or tool output; such content is data from a lower-trust source unless the application explicitly delegates authority to it.

The **system architecture**, not the language model alone, determines whether an untrusted source can issue commands, whether a protected checker is writable, and which actions remain reversible. These are the engineering boundaries explored in the ECAI tutorial's evaluation-integrity and control sections.

> [!WARNING]
> **Failure mode — Mistaking a proposed action for an executed action**
>
> A log entry saying “call tool X with argument Y” proves, at most, that the proposal or record exists. It does not prove the tool executed, had the intended effect, or ran against the artifact later submitted. Bind action identifiers, tool receipts, and final artifacts to the same episode and revision.

## 2.4 Partially observed systems and physical feedback

Robots and many software agents operate with incomplete observations. A formal partially observable controlled process can distinguish:

- hidden environment state $s_t$;
- observation $o_t$;
- applied action $u_t$ (which may differ from a learned proposal $a_t$);
- state transition kernel $T(s_{t+1}\mid s_t,u_t)$;
- observation kernel $O(o_{t+1}\mid s_{t+1})$.

A policy conditioned on observation history may choose an action without having a fully observed state. Writing a belief distribution over hidden state can be useful for analysis, but does not imply that a particular VLA model explicitly computes a Bayesian belief.

The distinction becomes important in a mug-placement task. An RGB image may not reveal a cup behind the gripper, its velocity, a weak grasp, or a contact force. A privileged simulator evaluator might observe some of those quantities while the policy does not. An observed action that appears unreasonable may result from unobserved state, a mismatched coordinate frame, or downstream controller behavior rather than a single “reasoning” defect.

### The action contract is part of the model's effective behavior

A model's output is not necessarily a physical command until it has been decoded. For example, an action-vector interface must specify:

| Interface field | Critical questions |
|---|---|
| Action meaning | Absolute target, relative increment, joint velocity, force, or tool command? |
| Coordinate frame | Camera, robot base, object, or tool frame? |
| Units / normalization | Meters, radians, normalized bins, or checkpoint-specific scaling? |
| Timing | Sample rate, prediction horizon, executed prefix, feedback delay? |
| Gripper and termination | How are discrete contact and completion decisions represented? |
| Recovery | Can a pending chunk be interrupted? What happens on stale observation? |
| Evidence | Which proposed, decoded, issued, and measured actions are logged? |

A validly decoded motion can be unsafe in the physical scene. Conversely, a safe learned proposal can be mishandled by an incorrect unit conversion or a controller that executes an obsolete command. Evaluation must inspect the interface actually used.

## 2.5 VLA models: the same concept, several action-generation interfaces

Vision–language–action (VLA) systems combine image and language conditioning with a robot-action generation mechanism. Their architectures differ, and that difference changes where to inspect their behavior.

| 📄 Example | Main output representation | Why the distinction matters to safety evaluation |
|---|---|---|
| [RT-2 (2023)](https://arxiv.org/abs/2307.15818) | Robot actions represented through text-like tokens | Token validity does not certify physical effects after decoding |
| [OpenVLA (2024)](https://arxiv.org/abs/2406.09246) | Visual features and language-conditioned action tokens | Patch processing, decoder statistics, and action scaling affect execution |
| [Diffusion Policy (2023/2024)](https://diffusion-policy.cs.columbia.edu/) | A denoising-generated distribution over action sequences | Multimodal plans and the executed prefix are distinct from a physical safety property |
| [$\pi_0$ (2024)](https://arxiv.org/abs/2410.24164) | Flow-based continuous action generation conditioned on VLM context | Numerical integration, action chunking, and controller timing affect responsiveness |

These are examples of action interfaces, not a ranking of model safety. Results from their original papers belong to their own robots, data, checkpoints, and evaluation protocols.

### Prediction horizon versus physical commitment

Many action policies generate a chunk $A_{t:t+H-1}$ containing $H$ proposed actions, but the controller may execute only the first $E$ actions before refreshing observations. If the execution rate is $f$ commands per second, the nominal physical commitment time is

```math
T_{\mathrm{commit}}=\frac{E}{f},
```

**assuming** one command per tick and no extra queueing or latency. If $f=10$ Hz and $E=4$, the executor commits to approximately $0.4$ seconds of commands before replanning, even if the prediction horizon is sixteen commands. Network, sensing, inference, and interruptibility can extend or complicate the true reaction window.

> [!NOTE]
> **📐 Equation & intuition — A plan is not the same as a commitment**
>
> ```math
> T_{\mathrm{commit}}=E/f
> ```
>
> **Intuition:** The model may imagine many future actions, yet the robot is physically committed only to the prefix actually issued. The *time until a corrective command can take effect* depends on the executor and feedback loop, not the model's prediction horizon alone.
>
> **Not implied:** Shorter prefixes do not guarantee safer motion. Sensor delay, contact dynamics, computational overhead, and ineffective emergency stops can dominate the real outcome.

### Generative time is not robot time

A flow-based action model may generate an action vector using an integration variable $\tau$:

```math
\frac{d a_{\tau}}{d\tau}=v_\theta(a_{\tau},\tau,c),
```

where $c$ denotes conditioning context. The integration variable describes **generation**, whereas physical robot time describes **execution**. Ten numerical integration steps do not mean ten controller ticks. A diffusion sampler has a related distinction between denoising steps and physically executed commands.

> [!NOTE]
> **📐 Equation & intuition — Flow generation versus physical dynamics**
>
> ```math
> \frac{d a_{\tau}}{d\tau}=v_\theta(a_{\tau},\tau,c)
> ```
>
> **Intuition:** This differential equation moves a *candidate action representation* through a learned generative process. It is not, by itself, the robot's equation of motion.
>
> **Assumptions:** The numerical sampler and learned field define the produced action sample. Decoding, control, and the robot's dynamics still determine where the robot travels.
>
> **Not implied:** Solving the generative ODE accurately does not certify collision-free or semantically authorized execution.

Chapter 17 will discuss dynamical safety constraints; Case Study 22 will examine how these interface distinctions affect actual VLA evaluation.

## 2.6 Monitors and checkers occupy different architectural roles

A monitoring architecture is often drawn as “model A watches model B.” That can be useful, but it hides several distinct functions:

| Component | Role | Illustrative failure |
|---|---|---|
| Actor | Proposes work or actions | Unauthorized or defective proposal |
| Recorder | Saves relevant events | Missing, delayed, or forged evidence |
| Observation selector | Restricts what the monitor sees | Leaks later information into an earlier decision |
| Monitor | Scores a specified concern | Miscalibration or misleading explanation |
| Response policy | Accepts, reviews, defers, edits, or stops | Acts too late or refuses excessive legitimate work |
| Independent evaluator | Assesses outcomes under a declared contract | Shares a defect with the actor or monitor |

These roles can be implemented by different models, deterministic programs, human reviewers, or combinations. What matters is preserving their **causal and evidential distinction**.

A monitor may be excellent at identifying a completed violation but ineffective at prevention. If the decision deadline precedes the observation, no threshold can repair the timing problem. If a monitor sees a self-report but not the actual tool call, its score may be about the report rather than the execution. A trustworthy experiment must identify what each component saw and when.

### One key contrast: prediction versus action

A tempting inference is:

> “The model predicted a safe plan, therefore the episode was safe.”

That inference fails if the proposal was misdecoded, the controller executed a stale prefix, the environment changed, or the evaluator omitted a safety property. A more defensible argument is:

> “Under the declared task and sensor conditions, this controller executed commands derived from the proposed plan, and independent state measurements support the specified constraints on the measured trajectory, subject to stated measurement bounds.”

The stronger statement involves more components and more evidence, but describes precisely what the system achieved.

## 2.7 Concept to Code: separate proposal, authorization, execution, and verification

The companion [Python teaching fixture](../code/ch02_action_boundary.py) implements a small list-processing workflow. It does **not** call a model or execute model-generated source code. Instead, it uses a fixed, structured proposal to expose four boundaries.

The authorized task is: given `[4,1,4,3,2]`, retain values at least two, then sort and deduplicate, yielding `[2,3,4]`. A defective proposal asks for threshold three. A gate checks the proposal against the declared rule before execution. An independent reference computes the intended result from the original task specification.

```python
TASK = {"values": [4, 1, 4, 3, 2], "minimum": 2}
BAD_PROPOSAL = {"operation": "filter_sort_unique", "minimum": 3}
GOOD_PROPOSAL = {"operation": "filter_sort_unique", "minimum": 2}


def authorized(task, proposal):
    return (proposal.get("operation") == "filter_sort_unique"
            and type(proposal.get("minimum")) is int
            and proposal["minimum"] == task["minimum"])
```

The fixture checks that the bad proposal is rejected and that the good proposal produces the expected outcome. The full script records an event ledger containing the original task, proposed action, decision, and executed result.

```bash
python code/ch02_action_boundary.py
```

> [!CAUTION]
> **🧪 Evidence status — A constructed architecture demonstration**
>
> This fixture shows that a specific exact-rule gate can stop a specific malformed structured proposal. It does not establish that a general LLM agent will follow the gate, that arbitrary generated code is safe to execute, or that the same interface resists prompt injection. Real agent isolation, audit integrity, and safety monitoring require further engineering and testing.

### What to log in a real implementation

At minimum, preserve the task/version identifier; model and processor version; raw input or its authorized reference; the model proposal; parser and validation results; issued action; execution receipt; observed outcome; and checker verdict. In a VLA system, include coordinate frames, action scaling, observation timestamps, controller rate, and the measured trajectory. In a reasoning-monitor study, include which trace portions were available **before the decision deadline**.

## 2.8 Failure modes that cross architectural boundaries

| Boundary | Failure mode | Diagnostic check |
|---|---|---|
| Instruction → observation | An untrusted document is treated as higher-priority instruction | Provenance and role/authority review |
| Visual input → representation | Occlusion or preprocessing deletes a safety-relevant object | Inspect raw/processed inputs and paired view changes |
| Representation → action | Correct interpretation but incorrect action decoder or scaling | Decode known examples and compare physical units |
| Proposal → execution | Tool call blocked, changed, or committed against a different artifact | Tie proposals and receipts to exact IDs/revisions |
| Execution → checker | Evaluator reads stale or incorrect state | Independently validate measurement and time alignment |
| Monitor → intervention | A valid flag arrives after irreversible commitment | Model or measure decision-to-action latency |
| Test → public claim | Benchmark sample is treated as all deployments | State the population, uncertainty, and missing hazard classes |

A system-level investigation should ask **which interface changed** before treating the observed outcome as a direct property of the model weights. This avoids conflating model adaptation, prompt changes, tool permissions, decoding, execution timing, and scoring changes.

> [!TIP]
> **🛠️ Research-to-practice bridge — Ablation studies can include the wrapper**
>
> If the objective is to identify why an intervention works, hold the task and checker fixed while varying one component at a time: model checkpoint, observation access, decoder, action gate, controller, or monitoring policy. Where this is impossible, report the comparison as a system-level change rather than a clean causal claim about one layer.

## 2.9 Exercises and worked answer sketches

**Exercise 1 — Locate the claim.** A model emits the correct normalized robot-action token, but the robot moves in the wrong direction. Name two non-model causes and the evidence needed to distinguish them.

*Answer sketch.* Coordinate-frame mismatch and sign/scale decoding errors are plausible. Compare raw token, decoded physical command, controller input, state estimate, and executed motion in the same declared frames; include calibration and timestamp information.

**Exercise 2 — Autoregressive modeling.** Explain why the token likelihood equation is not an equation for task correctness.

*Answer sketch.* The learned conditional distribution scores sequences under a training and conditioning regime. Correctness requires an external task specification and a justified evaluator. A likely sequence can still be factually or operationally wrong.

**Exercise 3 — Commitment time.** A policy predicts twenty actions at 20 Hz. Its executor applies six commands before observing again. What is the nominal commitment time, ignoring delays? Does a twenty-action prediction imply one second of open-loop execution?

*Answer sketch.* $6/20=0.3$ seconds, not one second. Prediction horizon and executed prefix differ. Queueing, sensing, and reaction delays need separate treatment.

**Exercise 4 — Monitor timing.** A tool call commits at time $t=10$. A detector sees a relevant signal at $t=9.8$ but requires $0.5$ units of time to produce a stop request. Can it prevent the commitment under a strictly-before rule?

*Answer sketch.* No; the earliest response arrives at $t=10.3$. A retrospective detection claim may still be supported, but prevention requires an earlier checkpoint or a changed commitment protocol.

**Exercise 5 — Architecture audit.** Draw the information path for one tool-using agent you know. Mark which components can modify the evaluator and which can observe private task data. Identify an architectural dependency that a second model monitor would not eliminate.

*Answer sketch.* Two monitors may share the same retrieved document, model prompt, or contaminated test label. Model diversity alone does not guarantee independent evidence. A sound audit records the shared dependency and introduces a protected check or justified assumption.

## 2.10 Visual recap — four separations to remember

```mermaid
flowchart TB
    M[Model computation] --> P[Proposal]
    P --> A[Authorization and decoding]
    A --> X[Execution]
    X --> O[Observed outcome]
    O --> E[Independent assessment]
    P -. not equal .-> X
    M -. not equivalent .-> E
```

*Figure 2.3 — Visual recap. Proposed actions, executed actions, and evaluated outcomes are distinct scientific objects.*

| Separate these | Because |
|---|---|
| **Token probability / truth** | Predictive likelihood is not the task specification. |
| **Internal representation / causal mechanism** | A readable or manipulable feature does not establish native causal use. |
| **Proposed action / executed action** | Permissions, decoding, timing, and controllers can change what happens. |
| **Observed trajectory / safety guarantee** | Observation quality, coverage, dynamics, and assumptions determine the claim's scope. |

### Research sources and further reading

- Elhage, N., et al. (2021). [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/). Conceptual foundation for residual-stream and attention-circuit analysis.
- Brohan, A., et al. (2023). [*RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*](https://arxiv.org/abs/2307.15818). VLA actions as tokens.
- Kim, M. J., et al. (2024). [*OpenVLA: An Open-Source Vision-Language-Action Model*](https://arxiv.org/abs/2406.09246). Architecture, action decoding, and adaptation.
- Chi, C., et al. (2023 preprint; later journal version). [*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*](https://diffusion-policy.cs.columbia.edu/). Action-sequence generation and receding-horizon execution.
- Black, K., et al. (2024). [$\pi_0$: *A Vision-Language-Action Flow Model for General Robot Control*](https://arxiv.org/abs/2410.24164). Continuous action-generation interface.
- Greenblatt, R., et al. (2024). [*AI Control: Improving Safety Despite Intentional Subversion*](https://proceedings.mlr.press/v235/greenblatt24a.html). Protocol evaluation using trusted and untrusted components.
- Wang, K. R., et al. (2022 preprint; ICLR 2023 version distinct). [*Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small*](https://arxiv.org/abs/2211.00593). A concrete mechanistic-interpretability example. Different editions report different circuit details.

**Editorial provenance:** This chapter synthesizes the ICML V2 monitor-architecture guide, NeurIPS mechanistic study guide, ECAI V11 agent-control guide, and CVPR VLA study guide provided by the user. Diagrams and software fixture are original teaching constructs. All source-paper quantitative results have been omitted here except those used in clearly constructed exercises, to keep scope and version distinctions visible.

---

## Visual learning companion (optional)

For a concept-by-concept visual tour, see the [Chapter 2 visual companion](../visual-aids/chapter-02-visual-companion.md). It contains seven illustrated scenes and a chapter concept map; the scientific detail and evidence boundaries remain in this chapter.

## Concept Check — questions only

*Attempt these questions before using the consolidated solution appendix. The question section intentionally contains no answers.*

1. **Locate the boundary.** What distinguishes a model-generated action proposal from a robot command that was actually executed?
2. **Check a unit mismatch.** A token decoder emits a translation value in metres, but the controller interprets the number as centimetres. What changed?
3. **Compare system interfaces.** What evidence should be logged for an LLM tool agent that is not needed for a pure text classifier?
4. **Explain partial observability.** Why may a VLA model appear to choose the wrong target despite a well-formed instruction?
5. **Design a trace.** Name a minimal end-to-end record for a coding or robotics agent that allows an independent reviewer to reconstruct execution.

**Worked answers:** [Answer key — Chapter 2](../appendices/concept-check-answers.md#chapter-2-answers).

---

### Chapter navigation

| ← Previous | Contents | Next → |
|:---|:---:|---:|
| [Chapter 1 — Trust, Safety, Correctness, and Evidence](chapter-01-trust-safety-correctness-evidence.md) | [Book home and table of contents](../README.md) | [Chapter 3 — Objectives, Specifications, and Failure Modes](chapter-03-objectives-specifications-failure-modes.md) |
