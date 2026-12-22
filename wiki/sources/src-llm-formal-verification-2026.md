---
title: "LLMs are making formal software verification feasible at a much larger scale"
type: source
tags: [agent, LLM, formal-verification, software-correctness, proof-reuse]
created: 2026-11-24
last_updated: 2026-12-21
status: cross-verified
sources: [lucas2026formalverification]
citation_key: lucas2026formalverification
url: https://www.anthropic.com/research/formal-verification
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "Existing fuzz targets supply bounded, machine-checkable specifications for compiled binaries, while language-model agents write and reuse proofs."
lineage: []
task: LLM-assisted proof of software properties
venue: Anthropic research article
author: Keane Lucas et al.
publication_date: 2026-10-22
source_manifest_sha256: a20c82149a200195d56409e1077d6547435df264db8b0ba85f8e523f11838b95
source_extract_sha256: 1c831092a946fd608e7c40110db60e769750f4f9dfd2ff8e4547d31c8988c2c8
appendix_revision: 2026-11-17
appendix_sha256: 96abe7c2eb1e6e5c9243190f2b64636c70e6609d9c07672c420a532c50f36135
appendix_extract_sha256: 1ed97381d4e9c0dfc8bd8a9806eac9dca8494759dc62ce9a7344fa8558fed502
audit_scope: facts-and-teaching
audited_on: 2026-12-21
audited_by: paper-audit-v0.26.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0031 § 2026-12-20 audit addendum p188, approval 9 and ADR 0032 (mixed authorship: Codex ingest 95b16f2a + Claude pre-audit step FIX-0, FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-21-0109-src-llm-formal-verification-2026.md
cross_model_verified_on: 2026-12-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# LLMs are making formal software verification feasible at a much larger scale (2026)

Keane Lucas and colleagues report experiments by Anthropic in collaboration with Theorem, which is the collaborator's name here and not a mathematical statement. The captured page names Lucas first and gives the publication date as October 22, 2026 (L39:C39884, L39:C32387, L39:C45553). The revised appendix is dated November 17, 2026 (appendix p. 1, lines 1–5). [Anthropic article](https://www.anthropic.com/research/formal-verification) · [Revised appendix](https://assets.claude.com/044c0e76168185e89a7d069ac71a55db70e2dc10.pdf)

This page uses the browser serialization and annotation-safe appendix admitted in ADR 0031. Article locators give a text record's line and column in the capture. Appendix locators use physical PDF pages and global extract lines. Publisher-response byte equivalence and capture time remain unverified.

## TL;DR

The authors turn existing fuzz tests into mathematical statements about compiled RISC-V binaries. Claude patches the bugs it finds and writes proofs, and the Rocq kernel checks the proofs. The authors report successful proofs for 239 entry points across 123 OSS-Fuzz libraries, under specified input, machine and execution conditions (L39:C48776, L39:C54380, L39:C53687).

## 🎓 For the newcomer

- **Intuition**. A test runs a program on selected inputs. Fuzzing runs it on enormous numbers of semirandom and mutated inputs, with no guarantee that every code path is exercised (L39:C49624). A proof starts by naming the rule the program must obey and shows that the rule follows, for every input within scope, from a formal description of how the machine behaves. Here a language model writes the argument, and a proof checker checks it against that rule.
- **Prerequisites**. A [language model](../concepts/language-model.md) generates the proof text. [ReAct](src-react-2022.md) illustrates how model-generated steps can interact with external tools. Here the specification is the rule the proof must establish, and the formal semantics describe the machine behaviours that the proof can cover.
- **Analogy**. Imagine checking an analysis pipeline against prespecified eligibility and output rules. Trying many synthetic records may reveal cases where the rules fail. Proving what the implemented rule does for every eligible record would require an explicit description of what counts as eligible and how the program handles each record. The resulting argument would apply within those stated conditions.
- **Why it mattered**. Many projects already maintain fuzz targets. Turning those targets into proof specifications lets the authors verify properties of existing compiled code (L39:C48776, L39:C52099). Agents could also copy a finished proof and adapt it to another program, because most of a proof concerns code that every program contains (L39:C70306). The appendix states a present limit: each proof must still re-prove the whole process from scratch rather than import it (appendix p. 3, lines 103–106).

## Background

Formal verification needs a precise specification. A full specification of a large application can be hard to write, while a maintainer's fuzz target already encodes behaviours whose violation should fail a test. The report starts from these existing checks and models execution of the compiled program. The relevant coverage is the path space exercised through each selected entry point and the conditions of the theorem (L39:C47859, L39:C48776, L39:C49624, L39:C76279).

## Method

### From a fuzz target to a checked theorem

The authors compile an OSS-Fuzz entry point and its library to a RISC-V executable. Theorem's RISC-V instruction and Linux process semantics describe execution of the binary. A mechanically generated specification states the required property, Claude proposes a Rocq proof, and the Rocq kernel checks it. The trust assumptions include the formal machine and OS models, the theorem statement and the proof checker. The authors' fifth footnote also notes the hardware, OS and OCaml compiler on which the checker runs (L39:C53687, L39:C54380, L39:C56345–C56819, L39:C81906).

The appendix defines a crash as a fault, an abort or unmodeled behaviour. It describes separate no-crash obligations for the AddressSanitizer (ASan) and plain builds, plus a limited behaviour-equivalence obligation. The observables are standard input and output, standard error, how the program exits and the final filesystem state. Memory layouts can differ. Timing lies outside this equivalence definition, and the appendix explains why a trace comparison alone can miss the distinction between a silent loop and a crash (appendix pp. 1–2, lines 16–62).

The article's introduction describes inputs less than 64 MB, all modeled Linux responses and all modeled memory layouts. The appendix states under 64 MiB for the paired-binary result on RISC-V Linux. The report's execution assumptions include a single-threaded static binary and a fixed memory budget. The limitation discussion identifies musl libc and distinguishes that setup from common x86 or ARM deployments with dynamic glibc linking (L39:C44287, L39:C54380, L39:C75805, appendix p. 2, lines 58–62).

### Patches and stronger properties

The attempts to prove these specifications discovered hundreds of bugs, many of them ones that a fuzzer would be unlikely to ever find (L39:C58350, L39:C59409). The authors let Claude fix the bugs it found: Claude patched the code, the specification was regenerated with the patched code, and Claude went on to prove that new specification. Those proofs therefore concern the patched code (L39:C58694). This leaves a risk that the model rewrites a program into one that trivially never crashes. To discourage this, the authors penalized any patch, offered extra credit for proving which inputs it changes and how few they are, and logged and audited the patches (L39:C82600).

An existing assertion can give the proof functional content. The revised appendix describes a LZO fuzz target that asserts successful compression and, when the decompression branch runs, successful decompression and recovery of the original length. A separate fuzz test directly checks data equality. The proof described for the first target established full round-trip correctness as a stronger result (appendix p. 6, lines 208–237 and 247–249).

## Results

| Experiment | Authors' reported result | Scope |
| --- | --- | --- |
| Main OSS-Fuzz effort | 239 entry points across 123 different libraries. About 180 million lines of Rocq were in proofs that passed the checker. A typical proof ran to about 600,000 lines, and the article gives a median executable length of 18,000 RISC-V instructions. | Proofs of specified properties on compiled entry-point binaries, some of them built from code that Claude had patched. Not every entry point of each library was verified, and the authors also publish specifications for fuzz tests they were not able to prove (L39:C54380, L39:C57808, L39:C58350, L39:C76279, appendix p. 3, lines 96–110). |
| Small verification-task benchmark | Opus 5.5 proved half the 36 tasks with about 40% fewer tokens than Opus 5. Figure 4 counts a task at the first successful attempt among three independent attempts with a 5M-token budget per attempt. | Smaller, adapted OSS-Fuzz programs with an input limit of 64 bytes and mini-ASan. The curve measures tokens per agent, while the main OSS-Fuzz result concerns larger binaries and a different input bound (L39:C54380, L39:C66081, L39:C67948, appendix p. 5, lines 184–202). |
| Proof sharing | Agents with a shared workspace needed 17% fewer tokens than when they worked alone. In Figure 5, the same task's average cost for an agent working alone was higher in 30 of the 34 completed proofs. Two of the 36 tasks lacked a completed solo proof. | Figure 5 describes the shared-workspace experiment. Figure 6 separately illustrates how agents copied an existing proof and adapted it to each new program (L39:C68644, L39:C69658, L39:C70306, L39:C72263). |
| Rust interpreter for a Python fragment | Verus checked the interpreter theorems for all 17 tiers against the project's formal semantics. The authors compared behaviour with CPython on over 1.7 million Python programs and report 99.95% agreement. In a comparison on an early version of the interpreter, five of seven deliberately injected bugs survived the random tests, while all seven broke the proof. | The proof covers the result when the interpreter returns within its formal model. Correspondence between the model and CPython was tested empirically on mostly randomly generated programs (L39:C64216, appendix pp. 2–3, lines 65–93). |
| zlib in the Linux kernel | Claude wrote a formal specification of RFC 1950, the document that defines the zlib compression file format, and proved that the Linux kernel's zlib implementation correctly implements it. The authors repeated this process for half a dozen other widely used libraries. | The proof concerns the x86-compiled binary, not RISC-V. It uses formal semantics of x86 that Claude generated and that were heavily tested, and the authors say they cannot be sure that these semantics are perfect (L39:C62754, L39:C83773). |

The appendix distinguishes around one billion Rocq lines written during proof attempts from the about 180 million lines that belonged to successful proofs. It reports 30 minutes to several hours of CPU time to check a proof. Its expert assessment describes verbose machine-level reasoning. It says that it remains to be seen whether agents can scale this style directly to more complex programs, and that experience from other agent-based verification projects suggests the answer might be no (appendix pp. 3–5, lines 96–110, 124–129, 146–181). The authors name production cost as one of the key limitations of LLM-assisted formal verification: the proofs can take hundreds of millions of tokens to produce (L39:C65555).

## Figures


- **Figures 1–3**, workflow illustrations. These figures are videos, and this page uses their captions only. The captions describe fuzzing, the flow from a compiled entry point to a Rocq-checked proof, and how a no-crash proof over all inputs rules out all crashes along any path reachable from the entry point (L39:C50890, L39:C53687, L39:C55848). Source: Lucas et al. (2026), *LLMs are making formal software verification feasible at a much larger scale*, Figs 1–3.
- **Figure 4**, Anthropic token-budget chart. Image description, which confirms no claim on this page: the vertical axis is the completed share of the 36 verification tasks, and the horizontal axis is token budget per agent. The image labels the plotted series Opus 5.5, Fable 5.1 and Opus 5. The caption describes the counting rule (L39:C67948). Source: Lucas et al. (2026), *LLMs are making formal software verification feasible at a much larger scale*, Fig 4.
- **Figure 5**, Anthropic shared-workspace animation. Image description, which confirms no claim on this page: arcs mark unchanged files shared between proofs in completion order. The caption defines the bars as the tokens spent writing each proof and the black lines as the same task's average cost for an agent working alone, and it gives the comparison counts (L39:C69658). Source: Lucas et al. (2026), *LLMs are making formal software verification feasible at a much larger scale*, Fig 5.
- **Figure 6**, Anthropic proof-file composition chart. Image description, which confirms no claim on this page: each column represents one program's complete proof by share of bytes, and the image labels the columns libcups, freerdp and libzmq. In the caption, the blocks are the parts of the proof, and each block shows how much was kept identical, lightly edited (same file, size within 2%), edited more, or newly written (L39:C72263). Source: Lucas et al. (2026), *LLMs are making formal software verification feasible at a much larger scale*, Fig 6.

## Key innovation

Derive a checkable specification from a maintained test and the binary it exercises, then use an LLM to write proofs for that constrained target. Checking the proof is a separate computation. Reuse is possible because many entry-point proofs reason about shared runtime components (L39:C48776, L39:C53687, L39:C70306).

## Lineage

This page records no individual predecessor. The closest statement concerns the Python-interpreter case study: “For this experiment, we chose a fragment of Python whose semantics is based on λπ, a core language into which its authors translate much of Python. We defined a formal semantics based on the paper’s semantics and Claude used it to prove the implementation of its interpreter while developing the code.” (appendix p. 3, lines 80–83). The article describes the task as proving that the interpreter adheres to the CPython semantics outlined in an academic paper (L39:C64216). Neither text says what the authors' own semantics takes from that paper or changes in it, so they do not settle whether the paper is the origin of that semantics or supplies a part of it.

The appendix prints the name λπ, while the article says only “an academic paper” (appendix p. 3, line 80, L39:C64216). Neither text gives the paper's authors or title. The paper that introduces a core language of that name for Python is Politz et al. (2013), linked at the end of this section.

The main OSS-Fuzz work uses Theorem's machine semantics and the Rocq checker as tools, and the article discusses Mathlib as an example of cumulative proof reuse (L39:C53687, L39:C72883). [Politz et al. (2013), *Python: The Full Monty*, author copy](https://cs.brown.edu/research/plt/dl/lambda-py/lambda-py.pdf)

## Connections

- [Related method — ReAct](src-react-2022.md). Model generation can be interleaved with tool outputs. In this project, the external result is acceptance of a proof against a formal statement. The article and appendix do not cite ReAct.
- [Related work — formal proof search in mathematics](src-formal-proof-search-math-2026.md). There, a language model revises proofs in Lean and a formal checker validates them. Here, the statements concern compiled programs and the main checker is Rocq. The article and appendix do not cite that work.
- [Background concept — language model](../concepts/language-model.md). Generating a candidate proof and checking its validity are distinct tasks.

## Common confusions

- **Verified entry point versus whole library**. A proof covers the chosen compiled driver and reachable behaviour under the given conditions. Other API calls, caller misuse and different deployments require their own coverage. The authors did not verify all the entry points of each library, and they add that even doing so would not cover the whole library (L39:C75805, L39:C76279). For the sanitizer proofs, the appendix says that the proofs cover around 20–50% of the program's code, as exercised by the fuzz driver (appendix p. 4, lines 140–143).
- **No crash versus complete memory safety**. A crash includes faults, aborts and unmodeled behaviour in the appendix's definition. ASan catches certain memory errors, and the paper notes incomplete coverage of memory-safety bugs (L39:C76279, appendix pp. 1–2, lines 16–62).
- **Proof versus specification validation**. Rocq checks the derivation of the stated theorem. Evidence that the model describes a real deployment or that the theorem captures intended behaviour is a different requirement (L39:C56345, L39:C74898). The page on [formal proof search in mathematics](src-formal-proof-search-math-2026.md) draws the same distinction for mathematical statements.
- **Interpreter proof versus CPython agreement**. The interpreter theorem concerns its stated semantics and the case where a result is returned. The CPython comparison is a test, not a proof. The article reports it as a comparison of the interpreter's behaviour with CPython, and the appendix as a test of the formal semantics against CPython (L39:C64216, appendix p. 3, lines 80–93).
- **Proof about a binary versus proof about source code**. The main effort proves properties of compiled binaries, with Rocq as the checker. The interpreter case study works at the source-code level: Verus proves that annotated Rust code satisfies its formal contracts, using the Z3 solver (L39:C54380, appendix pp. 2–3, lines 69–79 and 117–120).

## Glossary terms

- **RISC-V**. A processor design, like x86 or ARM, that defines the assembly instructions that software is compiled into (L39:C78946).
- **Fuzzer**. A testing engine that generates enormous numbers of semirandom and mutated inputs at an entry point to try to find a bug (L39:C49624).
- **Fuzz entry point**. Code that a project's developers write to pass test inputs into their library, such that any input that causes a crash is a bug they care about. This page also calls it a fuzz target (L39:C49624, L39:C79681).
- **Formal semantics**. Mathematical rules for how a particular machine or language executes (L39:C54380, appendix pp. 1 and 3).
- **ASan**. AddressSanitizer, compiler instrumentation that reports certain runtime memory errors (L39:C81135).
- **Mini-ASan**. The substitute for ASan in the 36-task benchmark. It checks every memory access in about 100 instructions, where the real runtime takes over 100,000 (appendix p. 5, lines 191–194).
- **Behavioural equivalence**. Within this appendix, matching read/write events and ending state for the paired binaries under the stated conditions (appendix p. 2, lines 35–62).
- **Proof checker**. In the main effort, the Rocq kernel, which checks whether a proof satisfies the supplied theorem statement (L39:C53687, L39:C56345).

## Quotes

- “a proof checker can’t tell you whether your spec matches reality” (L39:C74898).
- “Whenever the interpreter returns a result, that result is the one the formal semantics prescribes.” (Appendix p. 3, lines 89–90).

## Open Questions

- Which abstractions would reduce proof size and checking time for programs beyond the entry points studied here?
- What additional formal models and caller contracts would support guarantees on other architectures, deployment setups or public APIs?
- How much of the observed benefit of shared proofs carries over to larger programs or dependencies with less common runtime code?
