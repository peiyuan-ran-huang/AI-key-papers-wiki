> **Public reader edition**, a snapshot of the wiki on 2026-12-26. AI models wrote these pages, and AI models carry out the checks the README describes; drafts have not passed them, and no human expert has reviewed any page. What each page status means: [About page status](../README.md#page-status).

# AI Key Papers: overview

> A map of the wiki for a reader who is not a computer scientist. The full list of pages is in `wiki/index.md`. Counts are of 2026-12-26.

## What the wiki holds

The wiki explains papers of modern AI, from 2012 on and one from 1997, and their use in health research. It has two kinds of pages.

- **235 source pages.** Each explains one paper or report. The section "For the newcomer" gives the idea in plain words. Start there.
- **48 synthesis pages.** Each brings several source pages together: 39 concept pages (one idea), 7 comparison pages (several works side by side) and 2 lineage pages (the earlier works out of which the core of a paper grew).

All pages have passed the wiki's own checks (status `cross-verified`). These checks are made by AI models, not by people, and minor problems may remain. For an important claim, go back to the paper.

Each paper is counted once, under its main subject. The three largest topics are divided into groups, named in the last column.

| Topic | Source pages | What is in it |
|---|---|---|
| Health and biology | 93 | In groups: clinical decisions and advice; patient and cohort data; simulated interventions (models that predict how a cell or a person responds to a drug, a gene change or a change of behaviour); standards and governance; cells and omics (what can be measured in cells and tissues); proteins and molecules; medical images; automated research (AI that does biomedical research); evidence and knowledge (AI that finds and sums up what is already published); genomes and variants; drug discovery |
| Language | 38 | In groups: language models themselves; embeddings and retrieval (texts turned into lists of numbers, and finding texts by meaning); tuning and alignment (what is done to a model after its first training, for example so that it follows instructions) |
| Agents: language models that act in several steps | 37 | In groups: agents for research (in other fields than biomedicine, or in general); several agents together; reasoning and planning; memory (how an agent keeps and finds what it has seen); tools (how an agent uses other programs); self-improvement |
| Images | 17 | Recognising and finding things in images, and marking their outline |
| Images without labels, and transformers for images | 12 | Learning from pictures that nobody has labelled, and ViT, a transformer for images that learns from labels. Two later ones of that kind, DeiT and Swin, are counted under Images |
| Making images and other data | 11 | Models that produce new pictures or other data |
| General methods of machine learning | 10 | Methods not tied to text or images: how a model is trained (Adam), how a small model learns from a large one (distillation), training across several centres without pooling the data (federated learning), a layer that uses only a few of its many parts for each input (mixture of experts), learning from tables, and learning from networks of linked items |
| Images and text together | 8 | Models that link pictures and words |
| Learning by trial and error (reinforcement learning) | 8 | Learning from rewards: playing games, models that imagine the result of an action, and a language model trained to reason |
| People and society | 1 | So far one page: can a language model predict the results of social science experiments? Papers on what AI does to people and their work are registered, but have no page yet |

## A reading path through the 36 starting papers

The wiki began with 36 papers. They fall into six steps. Inside a step the papers are listed by year. The order helps with reading; it does not say that one paper grew out of another. For the Transformer family, see [transformer-lineage](lineages/transformer-lineage.md), which draws an arrow only where a paper itself shows that its core grew out of an earlier work.

1. **Recognising images.** [AlexNet](sources/src-alexnet-2012.md), [VGGNet](sources/src-vggnet-2014.md), [GoogLeNet](sources/src-googlenet-2014.md), [ResNet](sources/src-resnet-2015.md), [Batch normalization](sources/src-batchnorm-2015.md), [MobileNet](sources/src-mobilenet-2017.md), [EfficientNet](sources/src-efficientnet-2019.md). Finding and outlining objects: [U-Net](sources/src-u-net-2015.md), [Faster R-CNN](sources/src-faster-rcnn-2015.md), [YOLO](sources/src-yolo-2016.md). *Short of time: AlexNet and ResNet.*
2. **Language.** [Transformer](sources/src-transformer-2017.md), [GPT-1](sources/src-gpt-1-2018.md), [BERT](sources/src-bert-2018.md), [GPT-2](sources/src-gpt-2-2019.md), [RoBERTa](sources/src-roberta-2019.md), [T5](sources/src-t5-2019.md), [GPT-3](sources/src-gpt-3-2020.md). *Short of time: Transformer, BERT and GPT-3.*
3. **Images without labels, and transformers for images.** [MoCo](sources/src-moco-2019.md), [SimCLR](sources/src-simclr-2020.md), [ViT](sources/src-vit-2020.md), [MAE](sources/src-mae-2021.md). *Short of time: SimCLR and ViT.*
4. **Making images.** [VAE](sources/src-vae-2013.md), [GAN](sources/src-gan-2014.md), [StyleGAN](sources/src-stylegan-2019.md), [DDPM](sources/src-ddpm-2020.md), [Stable Diffusion](sources/src-stable-diffusion-2022.md), [DiT](sources/src-dit-2023.md). *Short of time: GAN and DDPM.*
5. **Images and text together.** [CLIP](sources/src-clip-2021.md), [DALL-E](sources/src-dall-e-2021.md), [BLIP](sources/src-blip-2022.md), [Flamingo](sources/src-flamingo-2022.md), [LLaVA](sources/src-llava-2023.md), [GPT-4V](sources/src-gpt-4v-2023.md). *Short of time: CLIP and LLaVA.*
6. **Learning by trial and error.** [DQN](sources/src-dqn-2013.md), [AlphaGo](sources/src-alphago-2016.md), [PPO](sources/src-ppo-2017.md). *Short of time: AlphaGo.*

## The synthesis pages by theme

Each page is listed once, with the question it answers.

**Building blocks of neural networks**

- [convolution](concepts/convolution.md): what does a small sliding filter compute, and what does it cost?
- [residual-connection](concepts/residual-connection.md): what changes when a group of layers adds to its input instead of replacing it?
- [normalization](concepts/normalization.md): how are the numbers inside a network put on a common scale, and which numbers are compared with each other?
- [softmax](concepts/softmax.md): how does a list of scores become a list of probabilities?
- [dropout](concepts/dropout.md): why switch off parts of a network at random during training?
- [attention](concepts/attention.md): how does a model look up what matters in its input?
- [self-attention](concepts/self-attention.md): what if the positions of one sequence look at each other?
- [cross-attention](concepts/cross-attention.md): how does one stream of information read from another?
- [embedding-space](concepts/embedding-space.md): what does it mean to turn words or images into lists of numbers?
- [tokenization](concepts/tokenization.md): how are texts, images and patient records cut into pieces that a model can read?
- [encoder-decoder](concepts/encoder-decoder.md): what does the reading part of a model do, what does the producing part do, and why do some models have only one?
- [mixture-of-experts](concepts/mixture-of-experts.md): how can a model hold many more parameters than it uses for one input?

**How models learn**

- [self-supervised-learning](concepts/self-supervised-learning.md): how can data without human labels supply their own training signal?
- [contrastive-learning](concepts/contrastive-learning.md): what is learned by pulling matching pairs together and pushing others apart?
- [data-augmentation](concepts/data-augmentation.md): what do cropped or recoloured copies of an image add?
- [transfer-learning](concepts/transfer-learning.md): how is something learned on one task used again on another?
- [fine-tuning](concepts/fine-tuning.md): how is a finished model trained further for a task?
- [scaling-laws](concepts/scaling-laws.md): how is a fixed computing budget best split between a larger model and more text, and why do two papers disagree?

**Language models and how to steer them**

- [language-model](concepts/language-model.md): what does a model that predicts text learn to do?
- [prompting](concepts/prompting.md): how does the input text alone steer a model?
- [zero-shot](concepts/zero-shot.md): can a model do a task without any example?
- [few-shot](concepts/few-shot.md): what do a few examples in the prompt change?
- [in-context-learning](concepts/in-context-learning.md): how can a model adapt while its weights stay fixed?
- [instruction-tuning](concepts/instruction-tuning.md): how is a model trained to follow instructions?
- [preference-optimisation](concepts/preference-optimisation.md): how is a model trained towards the answers that people prefer?
- [llm-reasoning](concepts/llm-reasoning.md): how is a model made to work through a problem in steps?
- [text-embedding-and-retrieval](concepts/text-embedding-and-retrieval.md): how are texts found by meaning and used to support an answer?
- [transformer-lineage](lineages/transformer-lineage.md): out of which earlier works did the Transformer and eleven later works grow?

**Agents**

- [tool-use](concepts/tool-use.md): how does a language model call an outside program, and how is that tested?
- [agent-memory](concepts/agent-memory.md): how do agents keep information that does not fit into their input?
- [ai-research-agent](concepts/ai-research-agent.md): which steps of research do such systems carry out, and on what evidence?
- [world-model](concepts/world-model.md): how can a model predict what happens next, in games and in medicine?
- [llm-agent-lineage](lineages/llm-agent-lineage.md): out of which earlier works did nineteen works on reasoning, tools, memory and agents grow?

**Images, and images with text**

- [image-network-designs](comparisons/image-network-designs.md): what did nine image networks, from AlexNet to Swin, set out to solve, and how do they differ?
- [diffusion-process](concepts/diffusion-process.md): how does a model make new images by removing noise step by step?
- [gan-vs-vae-vs-diffusion](comparisons/gan-vs-vae-vs-diffusion.md): how do three families of image generators differ?
- [two-stage-text-to-image-generation](comparisons/two-stage-text-to-image-generation.md): how do two systems turn a caption into a picture?
- [vision-language-pretraining](concepts/vision-language-pretraining.md): what does a model learn from pairs of images and texts?
- [vision-language-model-designs](comparisons/vision-language-model-designs.md): in which ways can an image model and a language model be joined?

**Health and biology**

- [ehr-foundation-model](concepts/ehr-foundation-model.md): what can be learned from many patients' coded health records?
- [medical-imaging-ai](concepts/medical-imaging-ai.md): in which three ways do computers learn to read medical images?
- [single-cell-foundation-model](concepts/single-cell-foundation-model.md): what do models of single cells learn, and what is a virtual cell?
- [federated-learning](concepts/federated-learning.md): how can several centres train one model while the raw data stay with each?
- [llm-assisted-evidence-synthesis](concepts/llm-assisted-evidence-synthesis.md): which steps of a literature review are language models used for, and how is the result checked?
- [medical-agent-evaluation](comparisons/medical-agent-evaluation.md): in which test environments are medical agents tried?
- [clinical-ai-diagnostic-evaluation](comparisons/clinical-ai-diagnostic-evaluation.md): how do four study designs test language models on clinical tasks?
- [clinical-ai-deployment-and-safety](concepts/clinical-ai-deployment-and-safety.md): what do papers ask for between a good test result and safe use in care?
- [ai-reporting-guidelines](comparisons/ai-reporting-guidelines.md): which checklist fits which kind of medical-AI study?

## What the map does not cover yet

- **Many source pages stand alone.** 162 of the 235 are used by at least one synthesis page. The other 73 can be read on their own.
- **Topics without a synthesis page.** Among them: finding objects in images, later self-supervised methods such as BYOL and DINO, game-playing systems such as DQN and AlphaGo, networks for sequences such as the LSTM and Mamba, networks for graphs, systems of several cooperating agents, and models of proteins and genomes.
- **Only two lineage pages.** The families of image networks and of image generators have none.
- **No glossary pages.** Terms are explained on the pages that use them.

## The full list of pages

Every content page of this edition, listed by a script: the source pages by topic (health and biomedicine first), the starting papers once more in a suggested reading order, and the concept, comparison and lineage pages. Each link gives the page's status; [what each status means](../README.md#page-status).

### Source pages by topic

Category and sub-class say what a paper is mainly about. They come from the wiki's list of all papers, not from the pages themselves. On these pages (13) the block at the top still names another category, given here in brackets; it is looked at again when the page is next checked: [OmicOS: a comprehensive omics ecosystem infrastructure and agent system for the AI era](sources/src-omicos-2026.md) (`agent`); [Kimi K3: Open Frontier Intelligence](sources/src-kimi-k3-2026.md) (`multimodal`); [Adam: A method for stochastic optimization](sources/src-adam-2014.md) (`cv`); [Distilling the Knowledge in a Neural Network](sources/src-knowledge-distillation-2015.md) (`cv`); [Communication-efficient learning of deep networks from decentralized data (FedAvg)](sources/src-fedavg-2016.md) (`nlp`); [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer (MoE)](sources/src-moe-2017.md) (`nlp`); [Semi-Supervised Classification with Graph Convolutional Networks](sources/src-gcn-2016.md) (`nlp`); [Graph Attention Networks](sources/src-gat-2017.md) (`nlp`); [Federated learning: challenges, methods, and future directions](sources/src-fl-challenges-2019.md) (`nlp`); [A field guide to federated optimization](sources/src-fl-field-guide-2021.md) (`nlp`); [Advances and open problems in federated learning](sources/src-fl-open-problems-2019.md) (`nlp`); [TabPFN: A transformer that solves small tabular classification problems in a second](sources/src-tabpfn-2023.md) (`health-bio`); [Large language models can predict the results of social science experiments](sources/src-llm-social-science-2026.md) (`nlp`).

#### Health and biomedicine (`health-bio`)

93 pages: 93 cross-verified.

##### Clinical decisions and advice (`clinical-decision`)

Language models and agents that handle the case of one person as a clinician or health adviser would, and tests of how well they do it. 17 pages: 17 cross-verified.

- [Almanac Copilot: Towards Autonomous Electronic Health Record Navigation](sources/src-almanac-copilot-2024.md) (2024, cross-verified)
- [EHR-R1: A Reasoning-Enhanced Foundational Language Model for Electronic Health Record Analysis](sources/src-ehr-r1-2025.md) (2025, cross-verified)
- [MedAgentBench: A Virtual EHR Environment to Benchmark Medical LLM Agents](sources/src-medagentbench-2025.md) (2025, cross-verified)
- [Towards accurate differential diagnosis with large language models (AMIE)](sources/src-amie-ddx-2025.md) (2025, cross-verified)
- [Advancing conversational diagnostic AI with multimodal reasoning (multimodal AMIE)](sources/src-amie-multimodal-2026.md) (2026, cross-verified)
- [AgentClinic: a multimodal benchmark for tool-using clinical AI agents](sources/src-agentclinic-2026.md) (2026, cross-verified)
- [Benchmarking large language model-based agent systems for clinical decision tasks](sources/src-clinical-agent-benchmark-2026.md) (2026, cross-verified)
- [General-purpose large language models outperform specialized clinical AI tools on medical benchmarks](sources/src-llm-vs-clinical-ai-2026.md) (2026, cross-verified)
- [LLM-assisted systematic review of large language models in clinical medicine](sources/src-llm-assisted-sr-llm-clinical-2026.md) (2026, cross-verified)
- [Medical interpretability and knowledge maps of large language models](sources/src-medical-interpretability-2025.md) (2026, cross-verified)
- [MedRSI: Recursive Self-Improvement for Medical Agents via Clinically Aligned Self-Evolution](sources/src-medrsi-2026.md) (2026, cross-verified)
- [On-premise medical AI agents for reliable clinical decision-making](sources/src-onpremise-medical-agents-2026.md) (2026, cross-verified)
- [Performance of a large language model on the reasoning tasks of a physician](sources/src-llm-physician-reasoning-2026.md) (2026, cross-verified)
- [Sequential diagnosis with language models](sources/src-sequential-diagnosis-2026.md) (2026, cross-verified)
- [The anatomy of a personal health agent](sources/src-personal-health-agent-2026.md) (2026, cross-verified)
- [Towards autonomous medical artificial intelligence agents](sources/src-autonomous-medical-agents-2026.md) (2026, cross-verified)
- [Why specialist models still matter: a heterogeneous multi-agent paradigm for medical artificial intelligence (HetMedAgent)](sources/src-hetmedagent-2026.md) (2026, cross-verified)

##### Patient and cohort data (`patient-cohort-data`)

Learning from the records, cohorts, samples or body signals of many people, to describe, group or predict health. 10 pages: 10 cross-verified.

- [Scalable and accurate deep learning with electronic health records](sources/src-fhir-ehr-prediction-2018.md) (2018, cross-verified)
- [A full life cycle biological clock based on routine clinical data and its impact in health and diseases (LifeClock)](sources/src-ehrformer-lifeclock-2025.md) (2025, cross-verified)
- [Learning the natural history of human disease with generative transformers (Delphi-2M)](sources/src-delphi-2m-2025.md) (2025, cross-verified)
- [A Bayesian framework for longitudinal EHR and genetic discovery (ALADYNOULLI)](sources/src-aladynoulli-2026.md) (2026, cross-verified)
- [Advancing cancer detection and treatment using longitudinal routine clinical data](sources/src-oncoformer-2026.md) (2026, cross-verified)
- [An open benchmark and language models for AI in aging biology](sources/src-aging-biology-benchmark-2026.md) (2026, cross-verified)
- [Computable longitudinal patient journeys from structured and unstructured EHR data](sources/src-computable-patient-journeys-2026.md) (2026, cross-verified)
- [Large language models are powerful electronic health record encoders](sources/src-llm-ehr-encoders-2026.md) (2026, cross-verified)
- [Prediction of maternal and infant outcomes from longitudinal electronic health records with a mother–child AI agent](sources/src-mochiagent-2026.md) (2026, cross-verified)
- [Subtyping Alzheimer’s disease and Parkinson’s disease using longitudinal electronic health records](sources/src-ad-pd-ehr-subtyping-2026.md) (2026, cross-verified)

Also on this subject, but listed under another heading: [EHR-R1: A Reasoning-Enhanced Foundational Language Model for Electronic Health Record Analysis](sources/src-ehr-r1-2025.md) (2025, cross-verified)

##### Simulated interventions (`intervention-simulation`)

Models of how a cell, a person or a population responds to a chosen action, such as a drug or a change of behaviour. 7 pages: 7 cross-verified.

- [How to build the virtual cell with artificial intelligence: Priorities and opportunities](sources/src-ai-virtual-cell-2024.md) (2024, cross-verified)
- [A world model simulates the latent dynamics of human health (HealthFlux)](sources/src-healthflux-2026.md) (2026, cross-verified)
- [An operational perturbation proteomics-based virtual cell model](sources/src-perturbation-proteomics-vcm-2026.md) (2026, cross-verified)
- [How to build an AI-driven digital organism](sources/src-aido-2026.md) (2026, cross-verified)
- [Medical world models: representing medical states, modelling clinical dynamics and guiding intervention policies](sources/src-medical-world-models-2026.md) (2026, cross-verified)
- [Multimodal artificial intelligence for predictive and programmable virtual cells](sources/src-multimodal-ai-virtual-cells-2026.md) (2026, cross-verified)
- [World models for biomedicine](sources/src-biomedical-world-models-2026.md) (2026, cross-verified)

##### Standards and governance (`standards-governance`)

General questions of AI in health: reporting guidelines, validation, safety, regulation, data sharing. 13 pages: 13 cross-verified.

- [High-performance medicine: the convergence of human and artificial intelligence](sources/src-high-performance-medicine-2019.md) (2019, cross-verified)
- [Guidelines for clinical trial protocols for interventions involving artificial intelligence: the SPIRIT-AI extension](sources/src-spirit-ai-2020.md) (2020, cross-verified)
- [Reporting guidelines for clinical trial reports for interventions involving artificial intelligence: the CONSORT-AI extension](sources/src-consort-ai-2020.md) (2020, cross-verified)
- [The future of digital health with federated learning](sources/src-fl-digital-health-2020.md) (2020, cross-verified)
- [Reporting guideline for the early stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI](sources/src-decide-ai-2022.md) (2022, cross-verified)
- [TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods](sources/src-tripod-ai-2024.md) (2024, cross-verified)
- [A scoping review of the governance of federated learning in healthcare](sources/src-fl-governance-2025.md) (2025, cross-verified)
- [AI, health, and health care today and tomorrow: the JAMA Summit report on artificial intelligence](sources/src-jama-summit-ai-2025.md) (2025, cross-verified)
- [The TRIPOD-LLM reporting guideline for studies using large language models](sources/src-tripod-llm-2025.md) (2025, cross-verified)
- [A Classification of Safety Risks in Medical AI](sources/src-medical-ai-safety-risks-2026.md) (2026, cross-verified)
- [Four questions for AI-ready biological data](sources/src-ai-ready-biological-data-2026.md) (2026, cross-verified)
- [Medical superintelligence: foundations and aspirations](sources/src-medical-superintelligence-2026.md) (2026, cross-verified)
- [Will Autonomous AI Exceed AI-Aided Physicians as the Best Medical Care?](sources/src-autonomous-ai-vs-physicians-2026.md) (2026, cross-verified)

##### Cells and omics (`cells-omics`)

The measured state of cells and tissues: single-cell, spatial and multi-omics data, cell atlases, large general models trained on cell data. 8 pages: 8 cross-verified.

- [Transfer learning enables predictions in network biology](sources/src-geneformer-2023.md) (2023, cross-verified)
- [scGPT: toward building a foundation model for single-cell multi-omics using generative AI](sources/src-scgpt-2024.md) (2024, cross-verified)
- [Advancing AI for multi-omics and clinical data integration in basic and translational cancer research](sources/src-ai-multiomics-cancer-2026.md) (2026, cross-verified)
- [scBaseCount: An AI agent-curated, standardized, auto-updated single-cell data repository](sources/src-scbasecount-2026.md) (2026, cross-verified)
- [The Virtual Tissues foundation model resolves spatial proteomics across scales](sources/src-virtues-2026.md) (2026, cross-verified)
- [TranscriptFormer: a generative cell atlas across 1.5 billion years of evolution](sources/src-transcriptformer-2026.md) (2026, cross-verified)
- [UCE: a universal cell embedding foundation model for cell biology](sources/src-uce-2026.md) (2026, cross-verified)
- [Why machines don't speak biology: Toward native biological language models](sources/src-native-biological-lm-2026.md) (2026, cross-verified)

##### Proteins and molecules (`proteins-molecules`)

Structure, function, design and measurement of proteins, metabolites and other molecules. 11 pages: 11 cross-verified.

- [Highly accurate protein structure prediction with AlphaFold](sources/src-alphafold2-2021.md) (2021, cross-verified)
- [Evolutionary-scale prediction of atomic-level protein structure with a language model](sources/src-esmfold-2023.md) (2023, cross-verified)
- [Accurate structure prediction of biomolecular interactions with AlphaFold 3](sources/src-alphafold3-2024.md) (2024, cross-verified)
- [A high-level programming language for generative biology with Proto](sources/src-proto-2026.md) (2026, cross-verified)
- [AI proteomics: from protein identification to virtual cells](sources/src-ai-proteomics-2026.md) (2026, cross-verified)
- [Atomic functional site scaffolding in biopolymers with RFdiffusion3](sources/src-rfdiffusion3-2026.md) (2026, cross-verified)
- [Designing protein structures from natural language (Prompteina)](sources/src-prompteina-2026.md) (2026, cross-verified)
- [Language model-guided anticipation and discovery of mammalian metabolites](sources/src-metabolite-anticipation-2026.md) (2026, cross-verified)
- [MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics](sources/src-massnet-2026.md) (2026, cross-verified)
- [Programmable design of functional proteins from natural language](sources/src-programmable-protein-design-2026.md) (2026, cross-verified)
- [Speaking the language of science: toward a general-purpose generative foundation model for the natural sciences (LOGOS)](sources/src-logos-2026.md) (2026, cross-verified)

##### Medical images (`medical-imaging`)

Scans, pathology slides and photographs of patients as the main input, with general medical image-and-text models. 10 pages: 10 cross-verified.

- [Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs](sources/src-diabetic-retinopathy-2016.md) (2016, cross-verified)
- [Dermatologist-level classification of skin cancer with deep neural networks](sources/src-skin-cancer-classification-2017.md) (2017, cross-verified)
- [Large-scale pancreatic cancer detection via non-contrast CT and deep learning](sources/src-panda-2023.md) (2023, cross-verified)
- [AI-based large-scale screening of gastric cancer from noncontrast CT imaging](sources/src-grape-2025.md) (2025, cross-verified)
- [An expert-level generalist AI for abdominal CT diagnosis](sources/src-radar-2026.md) (2026, cross-verified)
- [An open vision-language model for diverse medical applications](sources/src-open-medical-vlm-2026.md) (2026, cross-verified)
- [End-to-end multimodal pathology foundation model with clinical dialogue](sources/src-prism2-2026.md) (2026, cross-verified)
- [Ensemble learning of pathology foundation models for precision oncology](sources/src-pathology-fm-ensemble-2026.md) (2026, cross-verified)
- [Foundation artificial intelligence models for health recognition by use of face photographs (FAHR-Face): a model development and validation study](sources/src-fahr-face-2026.md) (2026, cross-verified)
- [Large-scale esophageal cancer screening through noncontrast computed tomography and artificial intelligence](sources/src-eagle-2026.md) (2026, cross-verified)

##### Automated research (`research-automation`)

AI that does a biomedical researcher's work: forming hypotheses, analysing data, planning and running experiments. 6 pages: 6 cross-verified.

- [A multi-agent system for automating scientific discovery](sources/src-robin-2025.md) (2026, cross-verified)
- [Accelerating scientific discovery with Co-Scientist](sources/src-ai-co-scientist-2026.md) (2026, cross-verified)
- [Autonomous biomedical research with an artificial intelligence agent](sources/src-biomni-2026.md) (2026, cross-verified)
- [Introducing Quine: An AI research system designed for the complexity of biology](sources/src-quine-2026.md) (2026, cross-verified)
- [OmicOS: a comprehensive omics ecosystem infrastructure and agent system for the AI era](sources/src-omicos-2026.md) (2026, cross-verified)
- [Toward autonomous science with agentic artificial intelligence](sources/src-autonomous-science-agentic-ai-2026.md) (2026, cross-verified)

Also on this subject, but listed under another heading: [Computable longitudinal patient journeys from structured and unstructured EHR data](sources/src-computable-patient-journeys-2026.md) (2026, cross-verified); [MARRVEL-MCP: an agentic interface for Mendelian disease discovery via tool-augmented context engineering](sources/src-marrvel-mcp-2026.md) (2026, cross-verified)

##### Evidence and knowledge (`evidence-knowledge`)

AI that finds, extracts, links or summarises what is already published or curated. 6 pages: 6 cross-verified.

- [A foundation model for human-AI collaboration in medical literature mining](sources/src-medical-literature-mining-fm-2025.md) (2025, cross-verified)
- [Large language model powered knowledge graph construction for mental health exploration](sources/src-llm-kg-mental-health-2025.md) (2025, cross-verified)
- [Empowering biomedical evidence exploration and synthesis with deep knowledge graph research](sources/src-deepevidence-2026.md) (2026, cross-verified)
- [Guideline Machines](sources/src-guideline-machines-2026.md) (2026, cross-verified)
- [MARRVEL-MCP: an agentic interface for Mendelian disease discovery via tool-augmented context engineering](sources/src-marrvel-mcp-2026.md) (2026, cross-verified)
- [PubMind: literature-based genetic variant extraction and functional annotation using large language models](sources/src-pubmind-2026.md) (2026, cross-verified)

##### Genomes and variants (`genomics`)

DNA and RNA sequence, and genetic variation in people and pathogens. 2 pages: 2 cross-verified.

- [AlphaGenome Atlas: in silico mutagenesis of the entire human genome improves prioritization and interpretation of non-coding variants](sources/src-alphagenome-atlas-2026.md) (2026, cross-verified)
- [Genome modelling and design across all domains of life with Evo 2](sources/src-evo2-2026.md) (2026, cross-verified)

##### Drug discovery and development (`drug-discovery`)

Finding targets, and choosing, designing or testing drugs. 3 pages: 3 cross-verified.

- [Artificial intelligence in drug discovery — what it is, where we stand and the path forward](sources/src-ai-drug-discovery-2026.md) (2026, cross-verified)
- [DrugTargetWorld: A Synthetic Biobank for Training and Benchmarking AI Scientists](sources/src-drugtargetworld-2026.md) (2026, cross-verified)
- [XunZi, an AI biologist, reveals disease-modifying targets](sources/src-xunzi-2026.md) (2026, cross-verified)

#### AI agents (`agent`)

37 pages: 37 cross-verified.

##### Agents for research (`ai-for-research`)

Systems that do research, mathematics, scientific computing or scholarly writing; those shown mainly on biomedicine are under Health and biomedicine. 9 pages: 9 cross-verified.

- [Co-STORM: into the unknown unknowns: engaged human learning through participation in language model agent conversations](sources/src-co-storm-2024.md) (2024, cross-verified)
- [STORM: assisting in writing Wikipedia-like articles from scratch with large language models](sources/src-storm-2024.md) (2024, cross-verified)
- [Advancing mathematics research with AI-driven formal proof search](sources/src-formal-proof-search-math-2026.md) (2026, cross-verified)
- [ARIS: Autonomous Research via Adversarial Multi-Agent Collaboration](sources/src-aris-2026.md) (2026, cross-verified)
- [AutoResearch AI: Towards AI-Powered Research Automation for Scientific Discovery](sources/src-autoresearch-2026.md) (2026, cross-verified)
- [LLMs are making formal software verification feasible at a much larger scale](sources/src-llm-formal-verification-2026.md) (2026, cross-verified)
- [Reimagining research papers as interactive and reliable AI agents](sources/src-paper2agent-2026.md) (2026, cross-verified)
- [Scientific computing in the age of agentic AI: an exploratory field report](sources/src-agentic-scientific-computing-2026.md) (2026, cross-verified)
- [Towards end-to-end automation of AI research](sources/src-ai-research-automation-2026.md) (2026, cross-verified)

##### Several agents together (`multi-agent`)

Cooperation, debate and organisation of several agents, or of one model in several roles. 4 pages: 4 cross-verified.

- [AutoGen: Enabling next-gen LLM applications via multi-agent conversation](sources/src-autogen-2023.md) (2023, cross-verified)
- [CAMEL: Communicative agents for "Mind" exploration of large language model society](sources/src-camel-2023.md) (2023, cross-verified)
- [MetaGPT: Meta programming for a multi-agent collaborative framework](sources/src-metagpt-2023.md) (2024, cross-verified)
- [Exploring Super-agent Design: Towards a More Autonomous Agent System](sources/src-dsh-superagent-2026.md) (2026, cross-verified)

##### Reasoning and planning (`reasoning-planning`)

How one language model reasons, plans, searches and corrects itself. 10 pages: 10 cross-verified.

- [Chain-of-thought prompting elicits reasoning in large language models (CoT)](sources/src-cot-2022.md) (2022, cross-verified)
- [Language models as zero-shot planners: extracting actionable knowledge for embodied agents](sources/src-zero-shot-planners-2022.md) (2022, cross-verified)
- [Plan-and-Solve Prompting: Improving zero-shot chain-of-thought reasoning by large language models](sources/src-plan-and-solve-2023.md) (2023, cross-verified)
- [ReAct: Synergizing reasoning and acting in language models](sources/src-react-2022.md) (2023, cross-verified)
- [Reasoning with language model is planning with world model (RAP)](sources/src-rap-2023.md) (2023, cross-verified)
- [Reflexion: Language agents with verbal reinforcement learning](sources/src-reflexion-2023.md) (2023, cross-verified)
- [Self-consistency improves chain of thought reasoning in language models](sources/src-self-consistency-2022.md) (2023, cross-verified)
- [Self-Refine: Iterative refinement with self-feedback](sources/src-self-refine-2023.md) (2023, cross-verified)
- [Tree of thoughts: deliberate problem solving with large language models (ToT)](sources/src-tot-2023.md) (2023, cross-verified)
- [Language Agent Tree Search unifies reasoning, acting, and planning in language models](sources/src-lats-2023.md) (2024, cross-verified)

##### Memory (`memory`)

How an agent stores, retrieves and manages what it has seen. 7 pages: 7 cross-verified.

- [Generative agents: Interactive simulacra of human behavior](sources/src-generative-agents-2023.md) (2023, cross-verified)
- [MemGPT: Towards LLMs as operating systems](sources/src-memgpt-2023.md) (2023, cross-verified)
- [MemoryBank: Enhancing large language models with long-term memory](sources/src-memorybank-2023.md) (2023, cross-verified)
- [ENGRAM: Effective, lightweight memory orchestration for conversational agents](sources/src-engram-2025.md) (2025, cross-verified)
- [Mem0: Building production-ready AI agents with scalable long-term memory](sources/src-mem0-2025.md) (2025, cross-verified)
- [Reuse, Don't Recompute: Efficient Large Reasoning Model Inference via Memory Orchestration](sources/src-engram-r-2025.md) (2025, cross-verified)
- [Are we ready for an agent-native memory system?](sources/src-agent-native-memory-2026.md) (2026, cross-verified)

##### Tools and harness (`tools-harness`)

Tools, skills and the software that connects a model to programs and data. 6 pages: 6 cross-verified.

- [Gorilla: Large Language Model Connected with Massive APIs](sources/src-gorilla-2023.md) (2023, cross-verified)
- [HuggingGPT: Solving AI tasks with ChatGPT and its friends in Hugging Face](sources/src-hugginggpt-2023.md) (2023, cross-verified)
- [Toolformer: Language models can teach themselves to use tools](sources/src-toolformer-2023.md) (2023, cross-verified)
- [ToolGen: Unified Tool Retrieval and Calling via Generation](sources/src-toolgen-2024.md) (2025, cross-verified)
- [A Programming Paradigm for Spatiotemporal Composability](sources/src-cordis-2026.md) (2026, cross-verified)
- [Agent skills for large language models: Architecture, acquisition, security, and the path forward](sources/src-agent-skills-2026.md) (2026, cross-verified)

##### Self-improvement (`self-improvement`)

Systems that improve their own skills, code or data over time. 1 page: 1 cross-verified.

- [Dream-RSI: Recursive Self-Improvement through Evolving Worlds](sources/src-dream-rsi-2026.md) (2026, cross-verified)

#### Natural language processing (`nlp`)

38 pages: 38 cross-verified.

##### Language models themselves (`language-models`)

How language models are built, first trained, enlarged and made faster, reports on single models, and what they can and cannot do. 20 pages: 20 cross-verified.

- [Long Short-Term Memory](sources/src-lstm-1997.md) (1997, cross-verified)
- [Sequence to sequence learning with neural networks (Seq2Seq)](sources/src-seq2seq-2014.md) (2014, cross-verified)
- [Neural machine translation by jointly learning to align and translate (Bahdanau attention)](sources/src-bahdanau-attention-2014.md) (2015, cross-verified)
- [Attention is all you need (the Transformer)](sources/src-transformer-2017.md) (2017, cross-verified)
- [Improving language understanding by generative pre-training (GPT-1)](sources/src-gpt-1-2018.md) (2018, cross-verified)
- [BERT: Pre-training of deep bidirectional transformers for language understanding](sources/src-bert-2018.md) (2019, cross-verified)
- [Language models are unsupervised multitask learners (GPT-2)](sources/src-gpt-2-2019.md) (2019, cross-verified)
- [RoBERTa: a robustly optimized BERT pretraining approach](sources/src-roberta-2019.md) (2019, cross-verified)
- [Exploring the limits of transfer learning with a unified text-to-text transformer (T5)](sources/src-t5-2019.md) (2020, cross-verified)
- [Language models are few-shot learners (GPT-3)](sources/src-gpt-3-2020.md) (2020, cross-verified)
- [Scaling laws for neural language models](sources/src-scaling-laws-2020.md) (2020, cross-verified)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](sources/src-flashattention-2022.md) (2022, cross-verified)
- [Training Compute-Optimal Large Language Models (Chinchilla)](sources/src-chinchilla-2022.md) (2022, cross-verified)
- [LLaMA: Open and Efficient Foundation Language Models](sources/src-llama-2023.md) (2023, cross-verified)
- [Mamba: Linear-time sequence modeling with selective state spaces](sources/src-mamba-2023.md) (2023, cross-verified)
- [Gemma 2: Improving Open Language Models at a Practical Size](sources/src-gemma-2-2024.md) (2024, cross-verified)
- [Attention Residuals](sources/src-attnres-2026.md) (2026, cross-verified)
- [Kimi K3: Open Frontier Intelligence](sources/src-kimi-k3-2026.md) (2026, cross-verified)
- [Memory for Large Language Models](sources/src-llm-memory-survey-2026.md) (2026, cross-verified)
- [Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights](sources/src-weight-space-programming-2026.md) (2026, cross-verified)

##### Embeddings and retrieval (`embeddings-retrieval`)

Words and texts as lists of numbers, search by meaning, and answers supported by retrieved texts. 11 pages: 11 cross-verified.

- [Efficient estimation of word representations in vector space (Word2Vec)](sources/src-word2vec-2013.md) (2013, cross-verified)
- [Sentence-BERT: sentence embeddings using siamese BERT-networks (SBERT)](sources/src-sentence-bert-2019.md) (2019, cross-verified)
- [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](sources/src-hnsw-2016.md) (2020, cross-verified)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)](sources/src-rag-2020.md) (2020, cross-verified)
- [Text embeddings by weakly-supervised contrastive pre-training (E5)](sources/src-e5-2022.md) (2022, cross-verified)
- [C-Pack: packed resources for general Chinese embeddings (C-MTEB, C-MTP, BGE)](sources/src-c-pack-2023.md) (2023, cross-verified)
- [MTEB: Massive text embedding benchmark](sources/src-mteb-2022.md) (2023, cross-verified)
- [Text embeddings reveal (almost) as much as text](sources/src-embedding-inversion-2023.md) (2023, cross-verified)
- [M3-Embedding (BGE-M3): multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation](sources/src-bge-m3-2024.md) (2024, cross-verified)
- [Exploring large language models for knowledge graph completion](sources/src-llm-kg-completion-2023.md) (2025, cross-verified)
- [The Faiss library](sources/src-faiss-2024.md) (2026, cross-verified)

##### Tuning and alignment (`lm-tuning-alignment`)

What is done to a language model after pretraining: fine-tuning, learning from preferences, alignment. 7 pages: 7 cross-verified.

- [LoRA: Low-rank adaptation of large language models](sources/src-lora-2021.md) (2021, cross-verified)
- [Constitutional AI: Harmlessness from AI Feedback](sources/src-constitutional-ai-2022.md) (2022, cross-verified)
- [Training language models to follow instructions with human feedback (InstructGPT)](sources/src-instructgpt-2022.md) (2022, cross-verified)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](sources/src-dpo-2023.md) (2023, cross-verified)
- [Vicuna: an open-source chatbot impressing GPT-4 with 90%\* ChatGPT quality](sources/src-vicuna-2023.md) (2023, cross-verified)
- [Let's Verify Step by Step](sources/src-lets-verify-step-by-step-2023.md) (2024, cross-verified)
- [Jev: TypeSafe AI documentation, cookbooks, and reference](sources/src-jev-2026.md) (2026, cross-verified)

#### Computer vision (`cv`)

17 pages: 17 cross-verified.

- [ImageNet classification with deep convolutional neural networks (AlexNet)](sources/src-alexnet-2012.md) (2012, cross-verified)
- [Going deeper with convolutions (GoogLeNet / Inception)](sources/src-googlenet-2014.md) (2014, cross-verified)
- [Batch normalization: accelerating deep network training by reducing internal covariate shift](sources/src-batchnorm-2015.md) (2015, cross-verified)
- [Faster R-CNN: towards real-time object detection with region proposal networks](sources/src-faster-rcnn-2015.md) (2015, cross-verified)
- [U-Net: convolutional networks for biomedical image segmentation](sources/src-u-net-2015.md) (2015, cross-verified)
- [Very deep convolutional networks for large-scale image recognition (VGGNet)](sources/src-vggnet-2014.md) (2015, cross-verified)
- [Deep residual learning for image recognition (ResNet)](sources/src-resnet-2015.md) (2016, cross-verified)
- [You only look once: unified, real-time object detection (YOLO)](sources/src-yolo-2016.md) (2016, cross-verified)
- [Feature Pyramid Networks for Object Detection](sources/src-fpn-2016.md) (2017, cross-verified)
- [MobileNets: efficient convolutional neural networks for mobile vision applications](sources/src-mobilenet-2017.md) (2017, cross-verified)
- [EfficientNet: rethinking model scaling for convolutional neural networks](sources/src-efficientnet-2019.md) (2019, cross-verified)
- [End-to-End Object Detection with Transformers](sources/src-detr-2020.md) (2020, cross-verified)
- [Mask R-CNN](sources/src-mask-rcnn-2020.md) (2020, cross-verified)
- [Deformable DETR: Deformable Transformers for End-to-End Object Detection](sources/src-deformable-detr-2021.md) (2021, cross-verified)
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](sources/src-swin-2021.md) (2021, cross-verified)
- [Training data-efficient image transformers & distillation through attention](sources/src-deit-2020.md) (2021, cross-verified)
- [Segment Anything](sources/src-segment-anything-2023.md) (2023, cross-verified)

#### Multimodal and vision-language (`multimodal`)

8 pages: 8 cross-verified.

- [Learning transferable visual models from natural language supervision (CLIP)](sources/src-clip-2021.md) (2021, cross-verified)
- [Zero-shot text-to-image generation (DALL-E)](sources/src-dall-e-2021.md) (2021, cross-verified)
- [BLIP: Bootstrapping Language-Image Pre-training for unified vision-language understanding and generation](sources/src-blip-2022.md) (2022, cross-verified)
- [Flamingo: a visual language model for few-shot learning](sources/src-flamingo-2022.md) (2022, cross-verified)
- [The dawn of LMMs: preliminary explorations with GPT-4V(ision)](sources/src-gpt-4v-2023.md) (2023, cross-verified)
- [Visual instruction tuning (LLaVA)](sources/src-llava-2023.md) (2023, cross-verified)
- [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](sources/src-embeddinggemma-2-2026.md) (2026, cross-verified)
- [S1-Omni: A unified multimodal reasoning model for scientific understanding, prediction, and generation](sources/src-s1-omni-2026.md) (2026, cross-verified)

#### Generative models and diffusion (`generative`)

11 pages: 11 cross-verified.

- [Auto-encoding variational Bayes (the VAE)](sources/src-vae-2013.md) (2013, cross-verified)
- [Generative adversarial nets (GAN)](sources/src-gan-2014.md) (2014, cross-verified)
- [A style-based generator architecture for generative adversarial networks (StyleGAN)](sources/src-stylegan-2019.md) (2019, cross-verified)
- [Generative Modeling by Estimating Gradients of the Data Distribution](sources/src-ncsn-2019.md) (2019, cross-verified)
- [Denoising diffusion probabilistic models (DDPM)](sources/src-ddpm-2020.md) (2020, cross-verified)
- [High-resolution image synthesis with latent diffusion models (LDM / Stable Diffusion)](sources/src-stable-diffusion-2022.md) (2022, cross-verified)
- [Scalable diffusion models with transformers (DiT)](sources/src-dit-2023.md) (2023, cross-verified)
- [Video generation models as world simulators](sources/src-sora-2024.md) (2024, cross-verified)
- [ELF: Embedded Language Flows](sources/src-elf-2026.md) (2026, cross-verified)
- [Generative modeling via drifting](sources/src-drifting-2026.md) (2026, cross-verified)
- [Statistical Methods in Generative Artificial Intelligence](sources/src-stats-methods-genai-2026.md) (2026, cross-verified)

#### Vision transformers and self-supervised learning (`vit-ssl`)

12 pages: 12 cross-verified.

- [A simple framework for contrastive learning of visual representations (SimCLR)](sources/src-simclr-2020.md) (2020, cross-verified)
- [Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning](sources/src-byol-2020.md) (2020, cross-verified)
- [Momentum contrast for unsupervised visual representation learning (MoCo)](sources/src-moco-2019.md) (2020, cross-verified)
- [Unsupervised Learning of Visual Features by Contrasting Cluster Assignments](sources/src-swav-2020.md) (2020, cross-verified)
- [An image is worth 16x16 words: Transformers for image recognition at scale (ViT)](sources/src-vit-2020.md) (2021, cross-verified)
- [Barlow Twins: Self-Supervised Learning via Redundancy Reduction](sources/src-barlow-twins-2021.md) (2021, cross-verified)
- [Emerging Properties in Self-Supervised Vision Transformers](sources/src-dino-2021.md) (2021, cross-verified)
- [Exploring Simple Siamese Representation Learning](sources/src-simsiam-2021.md) (2021, cross-verified)
- [Masked autoencoders are scalable vision learners (MAE)](sources/src-mae-2021.md) (2021, cross-verified)
- [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](sources/src-ijepa-2023.md) (2023, cross-verified)
- [DINOv2: Learning Robust Visual Features without Supervision](sources/src-dinov2-2023.md) (2024, cross-verified)
- [Proving and Improving the Platonic Representation Hypothesis with JEPAs](sources/src-platonic-representation-jepa-2026.md) (2026, cross-verified)

#### Reinforcement learning (`rl`)

8 pages: 8 cross-verified.

- [Playing Atari with deep reinforcement learning (DQN)](sources/src-dqn-2013.md) (2013, cross-verified)
- [Mastering the game of Go with deep neural networks and tree search (AlphaGo)](sources/src-alphago-2016.md) (2016, cross-verified)
- [Proximal policy optimization algorithms (PPO)](sources/src-ppo-2017.md) (2017, cross-verified)
- [Recurrent world models facilitate policy evolution](sources/src-world-models-2018.md) (2018, cross-verified)
- [Dream to Control: Learning Behaviors by Latent Imagination](sources/src-dreamer-2019.md) (2020, cross-verified)
- [Mastering Atari, Go, chess and shogi by planning with a learned model](sources/src-muzero-2020.md) (2020, cross-verified)
- [Genie: Generative Interactive Environments](sources/src-genie-2024.md) (2024, cross-verified)
- [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](sources/src-deepseek-r1-2025.md) (2025, cross-verified)

#### General machine-learning methods (`ml-methods`)

10 pages: 10 cross-verified.

- [Adam: A method for stochastic optimization](sources/src-adam-2014.md) (2015, cross-verified)
- [Distilling the Knowledge in a Neural Network](sources/src-knowledge-distillation-2015.md) (2015, cross-verified)
- [Communication-efficient learning of deep networks from decentralized data (FedAvg)](sources/src-fedavg-2016.md) (2017, cross-verified)
- [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer (MoE)](sources/src-moe-2017.md) (2017, cross-verified)
- [Semi-Supervised Classification with Graph Convolutional Networks](sources/src-gcn-2016.md) (2017, cross-verified)
- [Graph Attention Networks](sources/src-gat-2017.md) (2018, cross-verified)
- [Federated learning: challenges, methods, and future directions](sources/src-fl-challenges-2019.md) (2020, cross-verified)
- [A field guide to federated optimization](sources/src-fl-field-guide-2021.md) (2021, cross-verified)
- [Advances and open problems in federated learning](sources/src-fl-open-problems-2019.md) (2021, cross-verified)
- [TabPFN: A transformer that solves small tabular classification problems in a second](sources/src-tabpfn-2023.md) (2023, cross-verified)

#### People and society (`people-society`)

1 page: 1 cross-verified.

- [Large language models can predict the results of social science experiments](sources/src-llm-social-science-2026.md) (2026, cross-verified)

### A reading path through the classics

The wiki began with these papers, grouped by field. Within each field they are listed in a suggested reading order; the order is not a claim that each paper builds on the one before it.

#### Computer vision (`cv`)

1. [ImageNet classification with deep convolutional neural networks (AlexNet)](sources/src-alexnet-2012.md) (2012, cross-verified)
2. [Very deep convolutional networks for large-scale image recognition (VGGNet)](sources/src-vggnet-2014.md) (2015, cross-verified)
3. [Going deeper with convolutions (GoogLeNet / Inception)](sources/src-googlenet-2014.md) (2014, cross-verified)
4. [Deep residual learning for image recognition (ResNet)](sources/src-resnet-2015.md) (2016, cross-verified)
5. [U-Net: convolutional networks for biomedical image segmentation](sources/src-u-net-2015.md) (2015, cross-verified)
6. [Batch normalization: accelerating deep network training by reducing internal covariate shift](sources/src-batchnorm-2015.md) (2015, cross-verified)
7. [Faster R-CNN: towards real-time object detection with region proposal networks](sources/src-faster-rcnn-2015.md) (2015, cross-verified)
8. [You only look once: unified, real-time object detection (YOLO)](sources/src-yolo-2016.md) (2016, cross-verified)
9. [MobileNets: efficient convolutional neural networks for mobile vision applications](sources/src-mobilenet-2017.md) (2017, cross-verified)
10. [EfficientNet: rethinking model scaling for convolutional neural networks](sources/src-efficientnet-2019.md) (2019, cross-verified)

#### Natural language processing (`nlp`)

1. [Attention is all you need (the Transformer)](sources/src-transformer-2017.md) (2017, cross-verified)
2. [BERT: Pre-training of deep bidirectional transformers for language understanding](sources/src-bert-2018.md) (2019, cross-verified)
3. [Improving language understanding by generative pre-training (GPT-1)](sources/src-gpt-1-2018.md) (2018, cross-verified)
4. [Language models are unsupervised multitask learners (GPT-2)](sources/src-gpt-2-2019.md) (2019, cross-verified)
5. [RoBERTa: a robustly optimized BERT pretraining approach](sources/src-roberta-2019.md) (2019, cross-verified)
6. [Exploring the limits of transfer learning with a unified text-to-text transformer (T5)](sources/src-t5-2019.md) (2020, cross-verified)
7. [Language models are few-shot learners (GPT-3)](sources/src-gpt-3-2020.md) (2020, cross-verified)

#### Multimodal and vision-language (`multimodal`)

1. [Learning transferable visual models from natural language supervision (CLIP)](sources/src-clip-2021.md) (2021, cross-verified)
2. [Zero-shot text-to-image generation (DALL-E)](sources/src-dall-e-2021.md) (2021, cross-verified)
3. [BLIP: Bootstrapping Language-Image Pre-training for unified vision-language understanding and generation](sources/src-blip-2022.md) (2022, cross-verified)
4. [Flamingo: a visual language model for few-shot learning](sources/src-flamingo-2022.md) (2022, cross-verified)
5. [Visual instruction tuning (LLaVA)](sources/src-llava-2023.md) (2023, cross-verified)
6. [The dawn of LMMs: preliminary explorations with GPT-4V(ision)](sources/src-gpt-4v-2023.md) (2023, cross-verified)

#### Generative models and diffusion (`generative`)

1. [Auto-encoding variational Bayes (the VAE)](sources/src-vae-2013.md) (2013, cross-verified)
2. [Generative adversarial nets (GAN)](sources/src-gan-2014.md) (2014, cross-verified)
3. [A style-based generator architecture for generative adversarial networks (StyleGAN)](sources/src-stylegan-2019.md) (2019, cross-verified)
4. [Denoising diffusion probabilistic models (DDPM)](sources/src-ddpm-2020.md) (2020, cross-verified)
5. [High-resolution image synthesis with latent diffusion models (LDM / Stable Diffusion)](sources/src-stable-diffusion-2022.md) (2022, cross-verified)
6. [Scalable diffusion models with transformers (DiT)](sources/src-dit-2023.md) (2023, cross-verified)

#### Vision transformers and self-supervised learning (`vit-ssl`)

1. [An image is worth 16x16 words: Transformers for image recognition at scale (ViT)](sources/src-vit-2020.md) (2021, cross-verified)
2. [Masked autoencoders are scalable vision learners (MAE)](sources/src-mae-2021.md) (2021, cross-verified)
3. [A simple framework for contrastive learning of visual representations (SimCLR)](sources/src-simclr-2020.md) (2020, cross-verified)
4. [Momentum contrast for unsupervised visual representation learning (MoCo)](sources/src-moco-2019.md) (2020, cross-verified)

#### Reinforcement learning (`rl`)

1. [Playing Atari with deep reinforcement learning (DQN)](sources/src-dqn-2013.md) (2013, cross-verified)
2. [Mastering the game of Go with deep neural networks and tree search (AlphaGo)](sources/src-alphago-2016.md) (2016, cross-verified)
3. [Proximal policy optimization algorithms (PPO)](sources/src-ppo-2017.md) (2017, cross-verified)

### Concept pages

- [Agent memory](concepts/agent-memory.md) (cross-verified)
- [AI research agents](concepts/ai-research-agent.md) (cross-verified)
- [Attention](concepts/attention.md) (cross-verified)
- [Clinical AI deployment and safety](concepts/clinical-ai-deployment-and-safety.md) (cross-verified)
- [Contrastive learning](concepts/contrastive-learning.md) (cross-verified)
- [Convolution](concepts/convolution.md) (cross-verified)
- [Cross-attention](concepts/cross-attention.md) (cross-verified)
- [Data augmentation](concepts/data-augmentation.md) (cross-verified)
- [Diffusion process: making new data by learning to remove noise, step by step](concepts/diffusion-process.md) (cross-verified)
- [Dropout](concepts/dropout.md) (cross-verified)
- [EHR foundation model](concepts/ehr-foundation-model.md) (cross-verified)
- [Embedding space](concepts/embedding-space.md) (cross-verified)
- [Encoder and decoder: one part reads the input, the other produces the output](concepts/encoder-decoder.md) (cross-verified)
- [Federated learning](concepts/federated-learning.md) (cross-verified)
- [Few-shot learning](concepts/few-shot.md) (cross-verified)
- [Fine-tuning](concepts/fine-tuning.md) (cross-verified)
- [In-context learning](concepts/in-context-learning.md) (cross-verified)
- [Instruction tuning](concepts/instruction-tuning.md) (cross-verified)
- [Language model](concepts/language-model.md) (cross-verified)
- [LLM-assisted evidence synthesis](concepts/llm-assisted-evidence-synthesis.md) (cross-verified)
- [Medical-imaging AI: from task classifiers to foundation models and vision-language models](concepts/medical-imaging-ai.md) (cross-verified)
- [Mixture of experts: a model that uses only part of itself for each input](concepts/mixture-of-experts.md) (cross-verified)
- [Normalisation: rescaling the numbers inside a network](concepts/normalization.md) (cross-verified)
- [Preference optimisation: training a language model towards what people prefer](concepts/preference-optimisation.md) (cross-verified)
- [Prompting](concepts/prompting.md) (cross-verified)
- [Reasoning in large language models: one chain, many attempts, training with rewards](concepts/llm-reasoning.md) (cross-verified)
- [Residual connection: adding a block's input back to its output](concepts/residual-connection.md) (cross-verified)
- [Scaling laws: how to split a computing budget between model size and data](concepts/scaling-laws.md) (cross-verified)
- [Self-attention](concepts/self-attention.md) (cross-verified)
- [Self-supervised learning](concepts/self-supervised-learning.md) (cross-verified)
- [Single-cell foundation models and the idea of a virtual cell](concepts/single-cell-foundation-model.md) (cross-verified)
- [Softmax](concepts/softmax.md) (cross-verified)
- [Text embedding and retrieval: from text to vectors to grounded answers](concepts/text-embedding-and-retrieval.md) (cross-verified)
- [Tokenization: how text, images and patient records are cut into the pieces that a model reads](concepts/tokenization.md) (cross-verified)
- [Tool use: how language models call outside programs](concepts/tool-use.md) (cross-verified)
- [Transfer learning](concepts/transfer-learning.md) (cross-verified)
- [Vision-language pretraining (VLP)](concepts/vision-language-pretraining.md) (cross-verified)
- [World model](concepts/world-model.md) (cross-verified)
- [Zero-shot learning](concepts/zero-shot.md) (cross-verified)

### Comparison pages

- [Clinical-AI diagnostic evaluation: reader studies, virtual OSCE, curated benchmarks, and real-world queries](comparisons/clinical-ai-diagnostic-evaluation.md) (cross-verified)
- [GAN, VAE and diffusion: three families of generative image models](comparisons/gan-vs-vae-vs-diffusion.md) (cross-verified)
- [Image network designs: from AlexNet to Swin](comparisons/image-network-designs.md) (cross-verified)
- [Medical agent evaluation: simulated consultations, virtual records and stepwise diagnosis](comparisons/medical-agent-evaluation.md) (cross-verified)
- [Reporting guidelines for medical-AI studies: SPIRIT-AI, CONSORT-AI, DECIDE-AI, TRIPOD+AI and TRIPOD-LLM](comparisons/ai-reporting-guidelines.md) (cross-verified)
- [Two-stage text-to-image generation: discrete autoregressive tokens (DALL-E) vs latent diffusion (LDM / Stable Diffusion)](comparisons/two-stage-text-to-image-generation.md) (cross-verified)
- [Vision-language model designs: dual-encoder vs jointly-trained mixture vs frozen-LLM bridge](comparisons/vision-language-model-designs.md) (cross-verified)

### Lineage pages

- [Lineage of language-model agents: what each of nineteen works grew out of](lineages/llm-agent-lineage.md) (cross-verified)
- [Transformer lineage: what each of twelve works grew out of](lineages/transformer-lineage.md) (cross-verified)
