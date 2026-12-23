---
title: "A Programming Paradigm for Spatiotemporal Composability"
type: source
tags: [cordis, agent, programming-languages, dynamic-composition, effects, coeffects, hot-module-replacement]
created: 2026-10-05
last_updated: 2026-10-20
status: cross-verified
sources: [shi2026cordis]
citation_key: shi2026cordis
arxiv_id: "2608.25512"
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "The context paradigm combines runtime-tracked revertible effects with reactively resolved coeffects, giving a calculus and Cordis implementation for dynamic component composition under explicit recovery and independence conditions."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-19
task: dynamic-software-composition
venue: "arXiv preprint, 2608.25512v1 (26 August 2026), cs.PL; author repository describes it as under active revision."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A Programming Paradigm for Spatiotemporal Composability (2026)

**Source and version.** Yifan Shi, Wei Zhang and Tianyi Cui. The PDF assigns Shi to Peking University and DeepSeek-AI, Zhang to Peking University, and Cui to DeepSeek-AI (p. 1). Title, byline, abstract and length match the [arXiv v1 record](https://arxiv.org/abs/2608.25512v1); the [author repository](https://github.com/cordiverse/paper) gives citation key shi2026cordis (checked 2026-10-05). These records establish printed affiliations; institutional endorsement remains unestablished. Local source: supplied PDF, SHA-256 390775dbc9debdcf2ed1b076eed013387ca057630be3cb594617b2b742e48cf0. All 92 pages, including proofs and references, were read through the annotation-safe extract. This supplied paper has no separate appendix; source inventory listed no supplementary files.

**Classification caveat.** The agent category retains the registry's nearest available enum. Agent harnesses motivate the work, but its contribution is programming-language theory and software infrastructure. Architecture family other and paradigm other describe that contribution rather than a neural network or training objective. Self-evolving agent-harness validation remains future work (§8, p. 83).

## TL;DR

Cordis models loading a component as installing effects with recorded undo operations, and unloading as applying them while respecting dependents. Its **context paradigm** also makes dependencies explicit and reactive, so components activate/deactivate as providers appear or disappear. Formal guarantees concern context-mediated operations with valid inverses and suitable independence; evidence includes proofs and an observational Koishi case study, with external emissions and untrusted-code sandboxing outside those guarantees.

## 🎓 For the newcomer

- **Intuition.** Removing a plugin should remove what it installed, such as an event listener, without restarting every other plugin. It should also run only while its required services are available. Cordis records cleanup when an operation happens and uses declared dependencies to determine when a component runs (§§1, 3).
- **Prerequisites.** A component supplies functionality; a side effect changes surrounding software state; a dependency is something that functionality needs. For the theory, add function composition, a left inverse and observational equivalence. Software effects and dependency injection are forward references; how Cordis's reactive coeffects differ from dependency injection is a Common-confusions entry below. [MemGPT](src-memgpt-2023.md) provides a contrast for context: prompt/external memory differs from software context here.
- **Analogy — epidemiology workflow, explicitly an analogy.** Imagine a database connector, an analysis module needing it, and a reporting module needing the analysis service. Disabling the connector should let consumers finish cleanup before closing its resources. Re-enabling it permits activation again. This illustrates ordering and cleanup; it does not mean Cordis validates analyses or can unsend a delivered report. The latter is an external emission (§6.1).
- **Why it mattered.** The paper connects recovery theory, dependency resolution and a TypeScript implementation at component granularity instead of process/container restarts. Self-modifying agent infrastructure is a motivation and proposed validation direction, not an agent benchmark result (§§1.2.2, 5, 8).

## Background

Static composition resolves calls, imports and inheritance before execution. Dynamic composition changes components while the system runs. **Temporal composability** concerns recovery when a component leaves; **spatial composability** concerns inter-component requirements (§1.1).

The VSCode example reports that **87** of the top **100** extensions contain executable code and **7** declare extensionDependencies on non-built-in extensions. The footnote dates these observations to **June 9, 2026** (§1.2.1, pp. 4–5). These are the paper's historical observations, not a current Marketplace census or a Cordis comparative experiment. Process restarts and container orchestration are presented as coarser-grained substitutes (§1.2.3).

Effects describe environmental modifications; coeffects describe environmental requirements. The paper moves these concepts from static analysis to runtime mechanisms (§§2–3). Related work contrasts its approach with monadic libraries, context-/aspect-oriented programming, forward state migration, lexical resource management, initialization-time dependency wiring (dependency-injection frameworks), service-availability frameworks and value-level reactivity (§7).

## Method

### Revertible effects

The initial exact-state account represents an effect on context $`\Gamma`$ by

```math
\mathfrak{E}_{\Gamma}\coloneqq\Gamma\to\Gamma\times(\Gamma\to\Gamma).
```

For $`e(\gamma)=(\delta,g)`$, the witness requires $`g(\delta)=\gamma`$ at its application state (Definition 8, Eq. 12). This is **one-sided and state-specific**, not global two-sided reversibility. The caller supplies the atomic inverse.

The effect context stores state and inverse accumulator:

```math
\partial\Gamma\coloneqq\Gamma\times(\Gamma\to\Gamma).
```

Tracking and recovery are

```math
\mathop{\mathrm{track}}\nolimits_{\Gamma}(f,g)(\gamma,\varphi)=(f(\gamma),\varphi\circ g),
```

```math
\mathop{\mathrm{recover}}\nolimits_{\Gamma}(\gamma,\varphi)=(\varphi(\gamma),\mathop{\mathrm{id}}\nolimits_{\Gamma}).
```

These are Definitions 2, 3 and 6 (Eqs. 5, 6 and 9). Composition runs rightmost first; inverses accumulate in reverse execution order. If $`g(\gamma)=(\delta,s)`$ and $`f(\delta)=(\varepsilon,t)`$, then $`(f\diamond g)(\gamma)=(\varepsilon,s\circ t)`$ (Definition 9, Eq. 13). Witnessed effects are closed under $`\diamond`$ (Theorem 11).

**Lifting qualification.** Theorem 15 restores state on undoing a lifted effect, but restores the whole accumulator exactly only under the stronger uniform condition $`g\circ f=\mathop{\mathrm{id}}\nolimits_{\Gamma}`$. The general witnessed case preserves the recovery target; lifting does not automatically preserve membership in the higher-level witnessed-effect type (§3.1.2, pp. 14–15).

An **effect iterator** yields state, inverse and optional continuation at each step. Boundaries allow an activation to stop and accumulated effects to be undone. A single effect is the terminating-first-step special case. Local reversal is LIFO; recovery amid other components' work needs independence (§3.1.3).

### Reactive coeffects

The basic coeffect context $`\Sigma`$ is a finite dependent partial map from $`k\in K`$ to values of type $`\mathcal{V}_k`$ (Definition 19, Eq. 20). get(k) requires a present binding; set(k,v) requires an absent key, installs it and returns removal as inverse. An unmet precondition produces no transition (§3.2.1). Satisfaction of dependency set $`d`$ is

```math
\sigma\models d\coloneqq\forall k\in d.\ k\in\mathop{\mathrm{dom}}\nolimits(\sigma).
```

notify classifies changes as **activating** (false→true satisfaction), **deactivating** (true→false) or **neutral** otherwise (Definition 22, Eq. 24). Local satisfaction does not itself order providers' withdrawal after consumers' teardown.

**Isolation** redirects resolution through a realm. **Interception** carries metadata consulted on access. Each derives a context rather than mutating the shared table; discarding it removes the adjustment. Context-carried interception metadata takes priority over component declarations (§3.2.3). Interception changes need not alter satisfaction or trigger reload (§6.3).

### Context mediation and independence

The unified context is $`\Gamma_{\infty}\coloneqq\mu\Gamma.\ \Gamma\times(\Gamma\to\Gamma)\times\Sigma`$ (Definition 28, Eq. 29). Within the discipline, shared interactions pass through coeffects: operations at bindings, provisions of declared keys, and continuations (§3.3.1).

Recovery uses **observational equivalence**, not physical identity. Freeing memory does not restore heap layout, and discarding a name does not rewind its allocator. Values at a key are equivalent when all permitted finite tests of operations/yielded inverses agree on definedness and outcomes. Context equivalence compares chosen keys' bindings; effects and inverses must respect the relation (§3.3.2).

Independence requires forwards **and** yielded inverses to commute, and one iterator's transformations must not disturb the other's inverse or continuation (Definition 42). Operations preserve each other's outcomes as well (Definition 44). Disjoint key-local operations are independent; shared-key operations need a commutativity witness. Distinct route/listener registrations illustrate suitable representations; an ordered middleware chain does not (§3.4). Inverse correctness and coeffect commutativity remain author/provider obligations **not checked by the practical runtime** (§5.1.1).

### Components and lifecycle

A component carries required keys $`d`$, possible provision keys $`p`$ and witnessed iterator $`e`$. A **fiber** is an instance with parent, binding table, retirement flag, lifecycle, accumulator and **committed view** $`\omega`$. The view records provider **identity**, not merely value. The calculus has one possible provider per key; isolation extends this to a key–realm pair (§§4.1, 4.4).

Only active fibers publish for new consumers. A withdrawing provider stops publishing first, prompting consumer teardown while committed bindings remain accessible. The **L-Unload guard** defers provider recovery while an installed consumer resolves a key to it (§4.2.2).

Compact reading of **Table 1**; full premises remain in §4.2 (pp. 34–38; table p. 40):

| Rule | Action | State-map role |
|---|---|---|
| O-Insert | Add fresh inactive fiber with legal parent/disjoint provision | Identity; add entry |
| O-Retire | Set retirement flag at any state | Identity |
| O-Remove | Remove retired, inactive, empty-table fiber without children | Identity; remove entry |
| L-Begin | Inactive → Reloading at satisfied target | Identity; commit view/start accumulator |
| L-Iter | Reloading → Reloading with continuation | Apply iteration/compose inverse |
| L-Finish | Reloading → Active at unchanged target | Apply final iteration/compose inverse |
| L-Divert | Reloading → Unloading on changed target | Abort or land iteration; retain accumulated inverse |
| L-Leave | Active → Unloading on changed target | Identity; stop publishing |
| L-Unload | Unloading → Inactive when no consumer relies on it | Apply accumulator/discard view |

Confinement limits effects to declared/provided bindings and leaves control fields to the rules, except child instantiation. Its inverse retires the child instead of immediately removing it; lifecycle rules complete the cascade (§§4.2.1, 4.2.3).

### Implementation and loader

Cordis layers core library, declarative loader and application frameworks. **Table 2** maps theory to runtime (p. 58):

| Formal construct | Runtime counterpart |
|---|---|
| Context | ctx and context tree |
| Effect function/iterator | Callback returning/yielding inverses |
| Lifted effect | ctx.effect(callback) |
| Store/isolation/interception | ctx[@@store], ctx[@@isolate], ctx[@@intercept] |
| Get/set/isolate/intercept | ctx.get, ctx.set, ctx.isolate, ctx.intercept |
| Fiber/registry | fiber, ctx.registry |
| Name/requirements/provision | fiber.uid, fiber.inject, component's provide |
| Iterator/parent | fiber.apply, fiber.parent.fiber.uid |
| Derived realization | fiber.ctx |
| Lifecycle | fiber.state; LOADING is formal Reloading; FAILED carries error extension |
| Accumulator/view/target | fiber.dispose, fiber.committed, fiber.target |
| Available provider | An Impl whose provider is ACTIVE |
| Async handle | fiber.inertia |
| Insert/retire/remove | ctx.use and callback inverse; later dropping fiber/clearing uid |
| Begin/iterate/finish/divert | execute loop/guard, or reload chaining to unload |
| Leave/unload/guard | Mark UNLOADING, notify/await dependents, recover |
| Failure | Record error/set target to $`\bot`$ |

Algorithms **1–6** implement tracking, get/set, notification, instantiation, lifecycle and proxy access. Disposal is armed once to prevent repeated recovery. Async transitions are **inertial**: in-flight iterations land before obsolete activations unload; unloading completes before reloading. Equal-valued replacement by a different provider fiber is observed; overwrite within the same provider is not itself observed (§5.1.3). Proxy properties check declarations against committed views; bare ctx.get is a store lookup without that same check (§5.1.4).

Loader entries record id, url, isolate, intercept, config, disabled. Identity/module changes rebuild; isolation changes reassign realms (**Algorithm 7**); interception updates in place; configuration is handed to the component; disabling/enabling unloads or instantiates a fresh fiber. Group/include components support nesting (§5.2.1).

HMR classifies accepted/declined modules (**Algorithm 8**), detects stale entries through dependency trees (**Algorithm 9**), then invalidates caches with backups and replaces fibers (**Algorithm 10**). Import failure restores caches and rebuilds stale entries from previous components. An externals set identifies modules that cannot be hot-replaced. Rollback concerns caches/component swaps within the recovery boundary (§5.2.2).

## Results

### Formal results

| Result | Paper's guarantee | Conditions/boundary |
|---|---|---|
| Preservation — Theorem 64 | Rules preserve registry well-formedness | Legal rules/context-mediated form; single-source provisions |
| Recovery — Theorem 68; Corollary 69 | Withdraw contribution up to $`\simeq_K`$ on tables; terminal recovery empties own table | Witnesses/confinement/independence or guarded entanglement; control fields excluded |
| Ordering — Theorem 70 | Dependencies supplied at begin; consumers tear down before provider recovery; resolution readable | View/guard; values may still move through permitted operations |
| Resolution coherence — Theorem 71 | Continuing/finishing activation uses committed resolution; diversion recovers | Landing L-Divert can perform a started iteration against obsolete target before teardown |
| Progress — Theorem 73 | No lifecycle deadlock; finite lifecycle-only settling | Acyclic precedence, $`\mathop{\mathrm{len}}\nolimits(e_n)\leq K`$, finite names ever present; no new external orchestration steps |
| Confluence — Theorem 80 | Same orchestration yields equivalent settled states up to names; static final composition equivalent | Acyclic setting and total provision (completed activation installs every provision key); external emissions excluded |

The progress bound is $`S(n)\leq(K+3)(V(n)+1)`$; $`S(n)`$ counts lifecycle steps on $`n`$ and $`V(n)`$ target-view changes (Theorem 73, Eq. 60 and following statement, p. 49). It is a step bound, not measured latency/throughput.

**Recovery scope.** Theorem 68 composes other fibers' state maps; interpreting this as a run where the departing fiber never existed additionally excludes steps by fibers it instantiated (p. 46). Allocator representation, unbound locations and messages already sent lie outside table-recovery equality (§§3.3.2, 4.3.2, 6.1).

The failure extension rolls back accumulated effects and leaves an inactive failed fiber with an error, preventing retry against unchanged conditions. Recovery/preservation remain; confluence excludes failed fibers because schedules can differ in which fiber fails (§4.4, p. 56).

### Koishi adoption evidence

Over **four years**, Koishi accumulated **over 4000 community-contributed plugins**, including messaging adapters, storage drivers and user features. Its server chatbot and separate browser console illustrate Cordis applications, with removal, HMR and reactive activation examples (§5.3, pp. 69–70).

**Koishi uses Cordis v3; the paper presents Cordis v4**, with refined semantics/redesigned loader but shared core model (p. 69, footnote 4). The case supports existence/adoption, not a controlled test of every v4 mechanism. The authors identify a **single ecosystem**, **single host language**, observational evidence and no controlled comparator; overhead/productivity measurements remain future work (p. 70). The supplied paper has no agent benchmark/neural-model performance table; its two labeled tables describe rules and implementation correspondence.

## Figures

**[figure-extract-deferred]** Raster extraction into the wiki namespace is deliberately deferred. Annotation-safe full-page renders of Figure 1 and Tables 1–2 were viewed; summaries combine those views with text and distinguish captions from in-diagram labels. No cropped capture or figures_manifest is claimed.

Source: Shi, Zhang and Cui (2026), *A Programming Paradigm for Spatiotemporal Composability*, Figure 1 and Tables 1–2.

- **Figure 1 — lifecycle (p. 34).** Its caption identifies the empty node as an absent fiber. The diagram has Inactive, Reloading, Active, Unloading; rule names are **in-diagram labels**, including L-Iter's loop and L-Divert into Unloading. Adjacent text says O-Retire is omitted because it would loop at every state. Unlabeled commutative diagrams in §3 illustrate tracking/lifting rather than additional numbered figures.
- **Table 1 — rules as writes (p. 40).** Viewed before/after lifecycle, state maps and control-field edits; Method distinguishes retirement, recovery and removal.
- **Table 2 — theory-to-implementation correspondence (p. 58).** Viewed mapping of contexts, effects/coeffects, fibers, views, async handles, rules and failure; not performance measurements.
- **Algorithms 1–10 (pp. 59–69).** Source-text pseudocode covers the core and loader/HMR phases inventoried in Method; algorithms, not extra labeled figures or empirical tables.

## Key innovation

Inverse composition over component lifetimes works with reactive requirements and guarded teardown. Witnesses, observation-based independence and lifecycle rules link these to whole-system behavior. The paradigm overlays ordinary host code, with harnesses as prospective applications (§§3–5, 8).

## Lineage

**Builds on — conceptual foundations.** Section 2 calls effects/coeffects the “two theoretical pillars underlying our work” (p. 7). Section 1.3 names effect systems [16, 17] and coeffect systems [18, 19], then lifts their concepts to runtime mechanisms. Both objects are classes of work ("effect systems", "coeffect systems") cited as bundles, and no sentence attaches a derivation predicate to an individually named work, so no lineage key is emitted and `lineage` is an empty array. The emission test applies equally to an idea source and an implementation; the absence of a predecessor implementation is not the reason for withholding. References [16–19] denote *Notions of computation and monads*, *Adequacy for Algebraic Effects*, *Coeffects: unified static analysis of context-dependence*, and *Combining effects and coeffects via grading* in the source bibliography. They remain in prose so the foundations are not lost. These reference titles are transcribed from the paper's reference list (p. 84).

**Adjacent work.** Section 7 identifies reversible-effect semantics, availability-reactive services and interposed reclamation as close precedents while distinguishing their scope. MemGPT is an agent-memory example (§1.2.2, [12]), not a method Cordis extends. Koishi is the downstream application, with the v3/v4 qualification above. Those roles alone do not warrant per-work keys.

**Led to.** Harness validation and language/OS co-design are future directions, not established downstream results (§§6.7, 8). Withholding is not based on vault-page availability.

## Connections

- [src-memgpt-2023](src-memgpt-2023.md) (relates-to) — harness-memory example; prompt-memory context differs from software context (§1.2.2, [12]).
- software-effects (relates-to) — forward reference for modification/inverse tracking (§§2.1, 3.1).
- dependency-injection (relates-to) — forward reference for keyed access: §6.4 frames spatial composability as a dependency-injection problem, while §7.4 contrasts DI, which wires dependencies once at initialization and does not re-resolve them reactively, with Cordis's reactive coeffects (§§3.2, 6.4, 7.4).
- observational-equivalence (relates-to) — forward reference for interface-defined recovery equality (§3.3.2).

## Common confusions

- **Software versus LLM context.** Cordis mediates effects/dependencies; [MemGPT](src-memgpt-2023.md) manages prompt/external memory.
- **Temporal/spatial dimensions.** Recovery/removal versus requirements, not neural-attention dimensions (§1.1).
- **Composing versus inventing inverses.** Atomic correctness/commutativity remain unchecked author/provider obligations (§5.1.1).
- **Recovery versus compensation.** Emitted messages stay emitted; withholding/compensation needs extra semantics, whose equivalence does not automatically inherit the metatheory (§6.1).
- **Reactive coeffects versus dependency injection.** Section 6.4 frames spatial composability as a dependency-injection (DI) problem, and §3.2.3 says coeffect isolation gives finer-grained control than traditional DI. The difference is reactivity: DI frameworks inject dependencies at initialization, and when a provider is replaced or removed at runtime, existing dependents are neither deactivated nor re-initialized. In Cordis the notification mechanism triggers lifecycle transitions whenever a component's satisfaction predicate changes (§7.4).
- **Hierarchy versus dependencies.** The guard orders actual consumers, not every child before parent in all cases (§4.2.2).
- **Availability versus compatibility.** Present keys do not guarantee separately compiled interface compatibility; drift/collision motivate namespacing, peer constraints and structural compatibility (§6.6).
- **Cycles versus progress.** Mutual requirements can leave components inactive; the settling theorem assumes acyclic precedence. Section 6.5 discusses splitting integration concerns to remove cycles, with increased configuration and cognitive costs.
- **Mediation versus sandboxing.** Malicious code reaching host objects needs an external execution boundary (§6.3).
- **Reload versus migration.** Component-local memory does not survive unless in a longer-lived dependency; forward migration is future work (§7.3).
- **Lifecycle versus glitch-free reactivity.** Resolution coherence has diversion/recovery qualifications; Cordis supplies no FRP value-propagation turn (§7.4).

## Glossary terms

- **Temporal composability:** recover departing components' contributions within the recovery boundary.
- **Spatial composability:** manage requirements as providers change.
- **Revertible effect:** transformation returning an inverse witnessed at its application state.
- **Coeffect:** environmental requirement; keyed typed value/operations in the runtime account.
- **Accumulator:** composed inverses of effects performed.
- **Fiber:** component instance with lifecycle/committed view.
- **Committed view:** provider identities retained through teardown.
- **Observational equivalence:** agreement under interface tests, not identical physical state.
- **Realm:** context-specific key-resolution indirection.
- **Interception:** metadata-mediated access adjustment, distinct from provider selection.
- **Inertia:** finish in-flight work before the next transition.
- **Quiescence:** every fiber settled at target, no transition pending.
- **HMR:** in-process replacement with the described cache/component rollback.

## Quotes

> “an existence-and-adoption result rather than a quantitative one”

— §5.3, *Threats to validity*, p. 70; character sequence verified against the annotation-safe extract.

## Open Questions

- **Authors' validation:** How practical are rapid AI-generated component changes in self-evolving harnesses? (§8.)
- **Authors' empirical gap:** What overhead/productivity effects emerge against controlled baselines and beyond Koishi/TypeScript? (§5.3.)
- **Authors' dependency gap:** How can namespacing, versions and structural compatibility combine while preserving guarantees? (§6.6.)
- **Authors' design directions:** How should languages/OSs support contexts/resource inverses; how can forward migration coexist with retract-and-reapply updates? (§§6.7, 7.3.)
- **Proof and implementation scope:** This page reports the paper's theorems and implementation claims as the paper states them; it does not independently certify the proofs or the implementation.
