---
title: "LLMs are making formal software verification feasible at a much larger scale"
type: source
tags: [agent, LLM, formal-verification, software-correctness, proof-reuse]
created: 2026-11-24
last_updated: 2026-11-24
status: draft
sources: [lucas2026formalverification]
citation_key: lucas2026formalverification
url: https://www.anthropic.com/research/formal-verification
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "Existing fuzz targets supply bounded, machine-checkable specifications for compiled binaries, while language-model agents write and reuse proofs."
lineage: [politz2013pythonfullmonty]
task: LLM-assisted proof of software properties
venue: Anthropic research article
author: Keane Lucas et al.
publication_date: 2026-10-22
source_manifest_sha256: a20c82149a200195d56409e1077d6547435df264db8b0ba85f8e523f11838b95
source_extract_sha256: 1c831092a946fd608e7c40110db60e769750f4f9dfd2ff8e4547d31c8988c2c8
appendix_revision: 2026-11-17
appendix_sha256: 96abe7c2eb1e6e5c9243190f2b64636c70e6609d9c07672c420a532c50f36135
appendix_extract_sha256: 1ed97381d4e9c0dfc8bd8a9806eac9dca8494759dc62ce9a7344fa8558fed502
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# LLMs are making formal software verification feasible at a much larger scale (2026)

Keane Lucas and colleagues report experiments by Anthropic in collaboration with Theorem. The captured page names Lucas first and gives the publication date as October 22, 2026 (L39:C39884, L39:C32387, L39:C45553). The revised appendix is dated November 17, 2026 (appendix p. 1, lines 1–5). [Anthropic article](https://www.anthropic.com/research/formal-verification) · [Revised appendix](https://assets.claude.com/044c0e76168185e89a7d069ac71a55db70e2dc10.pdf)

This draft uses the browser serialization and annotation-safe appendix admitted in ADR 0031. Article locators use the capture's 1-based HTML line and 0-based column. Appendix locators use physical PDF pages and global extract lines. Publisher-response byte equivalence and capture time remain unverified.

## TL;DR

The authors turn existing fuzz tests into mathematical statements about compiled RISC-V binaries. Claude writes proofs, and the Rocq kernel checks them. The authors report successful proofs for 239 entry points across 123 OSS-Fuzz libraries, under specified input, machine and execution conditions (L39:C48776, L39:C54380, L39:C53687).

## 🎓 For the newcomer

- **Intuition**. A test runs a program on selected inputs. A proof starts by naming the rule the program must obey and checks whether it follows from the model for every input within scope. Here a language model writes the argument, and a proof checker checks it against that rule.
- **Prerequisites**. A [language model](../concepts/language-model.md) generates the proof text. [ReAct](src-react-2022.md) illustrates how model-generated steps can interact with external tools. Here the specification is the rule the proof must establish, and the formal semantics describe the machine behaviours that the proof can cover.
- **Analogy**. Imagine checking an analysis pipeline against prespecified eligibility and output rules. Trying many synthetic records may reveal cases where the rules fail. Proving what the implemented rule does for every eligible record would require an explicit description of what counts as eligible and how the program handles each record. The resulting argument would apply within those stated conditions.
- **Why it mattered**. Many projects already maintain fuzz targets. Turning those targets into proof specifications lets the authors verify properties of existing compiled code, and allows proof work on shared components to be reused (L39:C48776, L39:C73615).

## Background

Formal verification needs a precise specification. A full specification of a large application can be hard to write, while a maintainer's fuzz target already encodes behaviours whose violation should fail a test. The report starts from these existing checks and models execution of the compiled program. The relevant coverage is the path space exercised through each selected entry point and the conditions of the theorem (L39:C47859, L39:C48776, L39:C49624, L39:C76279).

## Method

### From a fuzz target to a checked theorem

The authors compile an OSS-Fuzz entry point and its library to a RISC-V executable. Theorem's RISC-V instruction and Linux process semantics describe execution of the binary. A mechanically generated specification states the required property, Claude proposes a Rocq proof, and the Rocq kernel checks it. The trust assumptions include the formal machine and OS models, the theorem statement and the proof checker. The authors' fifth footnote also notes the hardware, OS and OCaml compiler on which the checker runs (L39:C53687, L39:C54380, L39:C56345–C56819, L39:C81906).

The appendix defines a crash as a fault, an abort or unmodeled behaviour. It describes separate no-crash obligations for the AddressSanitizer (ASan) and plain builds, plus a limited behaviour-equivalence obligation. The observables are standard input and output, standard error, how the program exits and the final filesystem state. Memory layouts can differ. Timing lies outside this equivalence definition, and the appendix explains why a trace comparison alone can miss the distinction between a silent loop and a crash (appendix pp. 1–2, lines 16–62).

The article's introduction describes inputs less than 64 MB, all modeled Linux responses and all modeled memory layouts. The appendix states under 64 MiB for the paired-binary result on RISC-V Linux. The report's execution assumptions include a single-threaded static binary and a fixed memory budget. The limitation discussion identifies musl libc and distinguishes that setup from common x86 or ARM deployments with dynamic glibc linking (L39:C44287, L39:C54380, L39:C75805, appendix p. 2, lines 58–62).

### Patches and stronger properties

When Claude's proof work found a bug that the project fixed, the revised code was compiled and the specification regenerated for that binary. The authors penalized changes and rewarded proofs that characterized their behavioural impact. They also reviewed logged patches. These measures address the risk that a patch could meet a narrow proof obligation by discarding intended behaviour (L39:C58694, L39:C82600).

An existing assertion can give the proof functional content. The revised appendix describes a LZO fuzz target that asserts successful compression and, when the decompression branch runs, successful decompression and recovery of the original length. A separate fuzz test directly checks data equality. The proof described for the first target established full round-trip correctness as a stronger result (appendix p. 6, lines 208–237 and 247–249).

## Results

| Experiment | Authors' reported result | Scope |
| --- | --- | --- |
| Main OSS-Fuzz effort | 239 entry points across 123 different libraries. About 180 million lines of Rocq were in proofs that passed the checker. A typical proof ran to about 600,000 lines, and the article gives a median executable length of 18,000 RISC-V instructions. | Proofs of specified properties on compiled entry-point binaries, including binaries from patched code where applicable (L39:C54380, L39:C58694, appendix p. 3, lines 96–110). |
| Small verification-task benchmark | Opus 5.5 proved half the 36 tasks with about 40% fewer tokens than Opus 5. Figure 4 counts a task at the first successful attempt among three independent attempts with a 5M-token budget per attempt. | Smaller, adapted OSS-Fuzz programs with an input limit of 64 bytes and mini-ASan. The curve measures tokens per agent, while the main OSS-Fuzz result concerns larger binaries and a different input bound (L39:C66081, L39:C67948, appendix p. 5, lines 184–202). |
| Proof sharing | Agents with a shared workspace needed 17% fewer tokens than when they worked alone. Figure 5 gives 30 of the 34 completed comparisons as cheaper with sharing. Two of the 36 tasks lacked a completed solo proof. | Figure 5 describes the shared-workspace experiment. Figure 6 separately illustrates reuse of proof files across three larger programs (L39:C68644, L39:C69658, L39:C70306, L39:C72263). |
| Rust interpreter for a Python fragment | Verus checked the interpreter theorems for all 17 tiers against the project's formal semantics. The authors compared behaviour with CPython on over 1.7 million Python programs and report 99.95% agreement. Five of seven intentionally injected bugs survived the random tests, while all seven broke the proof. | The proof covers the result when the interpreter returns within its formal model. Correspondence between the model and CPython was tested empirically on mostly randomly generated programs (L39:C64216, appendix pp. 2–3, lines 65–93). |

The appendix distinguishes around one billion Rocq lines written during proof attempts from the about 180 million lines that belonged to successful proofs. It reports 30 minutes to several hours of CPU time to check a proof. Its expert assessment describes verbose machine-level reasoning and asks whether better abstractions are needed for harder programs (appendix pp. 3–5, lines 96–110, 124–129, 146–181).

## Figures


- **Figures 1–3**, Anthropic workflow illustrations. The captions describe fuzzing, the flow from a compiled entry point to a Rocq-checked proof, and how the proof rules out a crash reachable within that scope (L39:C50890, L39:C53687, L39:C55848). The three explanatory videos have caption coverage.
- **Figure 4**, Anthropic token-budget chart. The vertical axis is the completed share of the 36 verification tasks, and the horizontal axis is token budget per agent. The plotted series are Opus 5.5, Fable 5.1 and Opus 5 (L39:C67948). The still image was inspected.
- **Figure 5**, Anthropic shared-workspace animation. Arcs mark unchanged files shared between proofs in completion order. The caption defines the per-proof token bars and solo-cost markers (L39:C69658). Frames 0, 299 and 597 of the 598-frame GIF were inspected. The comparison counts come from the caption.
- **Figure 6**, Anthropic proof-file composition chart. Each column represents the share of proof bytes for one of libcups, freerdp and libzmq. In the caption, a lightly edited file is the same file with size within 2%. The blocks distinguish identical, lightly edited, more edited and new material (L39:C72263). The still image was inspected.

## Key innovation

Derive a checkable specification from a maintained test and the binary it exercises, then use an LLM to write proofs for that constrained target. Checking the proof is a separate computation. Reuse is possible because many entry-point proofs reason about shared runtime components (L39:C48776, L39:C53687, L39:C70306).

## Lineage

The Python-interpreter case study politz2013pythonfullmonty (builds-on) the $`\lambda\pi`$ semantics of Politz et al. The appendix says the project defined its own formal semantics for the fragment based on the paper's semantics (appendix p. 3, lines 80–85). The citation key is bibliographic-only. This link describes the interpreter case study. The main OSS-Fuzz work uses Theorem's machine semantics and the Rocq checker as tools, and the article discusses Mathlib as an example of cumulative proof reuse (L39:C53687, L39:C72883). [Politz et al., *Python: The Full Monty*, author copy](https://cs.brown.edu/research/plt/dl/lambda-py/lambda-py.pdf) · [Co-author's account of the reuse](https://posts.cs.brown.edu/2026/10/26/anthropic-formal-verification-work-builds-on-a-brown-cs-course-project/)

## Connections

- [Related method — ReAct](src-react-2022.md). Model generation can be interleaved with tool outputs. In this project, the external result is acceptance of a proof against a formal statement.
- [Background concept — language model](../concepts/language-model.md). Generating a candidate proof and checking its validity are distinct tasks.

## Common confusions

- **Verified entry point versus whole library**. A proof covers the chosen compiled driver and reachable behaviour under the given conditions. Other API calls, caller misuse and different deployments require their own coverage (L39:C75805, L39:C76279).
- **No crash versus complete memory safety**. A crash includes faults, aborts and unmodeled behaviour in the appendix's definition. ASan catches certain memory errors, and the paper notes incomplete coverage of memory-safety bugs (L39:C76279, appendix pp. 1–2, lines 16–62).
- **Proof versus specification validation**. Rocq checks the derivation of the stated theorem. Evidence that the model describes a real deployment or that the theorem captures intended behaviour is a different requirement (L39:C74898).
- **Interpreter proof versus CPython agreement**. The interpreter theorem concerns its stated semantics and the case where a result is returned. The CPython comparison reports agreement on a generated test set (L39:C64216, appendix p. 3, lines 80–93).

## Glossary terms

- **Fuzz entry point**. A test driver that passes inputs into selected library code and treats failures as bugs of interest (L39:C49624, L39:C79681).
- **Formal semantics**. Mathematical rules for how a particular machine or language executes (L39:C54380, appendix pp. 1 and 3).
- **ASan**. AddressSanitizer, compiler instrumentation that reports certain runtime memory errors (L39:C81135).
- **Behavioural equivalence**. Within this appendix, matching read/write events and ending state for the paired binaries under the stated conditions (appendix p. 2, lines 35–62).
- **Proof checker**. The Rocq kernel that checks whether a proof satisfies the supplied theorem statement (L39:C53687, L39:C56345).

## Quotes

- “a proof checker can’t tell you whether your spec matches reality” (L39:C74898).
- “Whenever the interpreter returns a result, that result is the one the formal semantics prescribes.” (Appendix p. 3, lines 89–90).

## Open Questions

- Which abstractions would reduce proof size and checking time for programs beyond the entry points studied here?
- What additional formal models and caller contracts would support guarantees on other architectures, deployment setups or public APIs?
- How much of the observed benefit of shared proofs carries over to larger programs or dependencies with less common runtime code?

