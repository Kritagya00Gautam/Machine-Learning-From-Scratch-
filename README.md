# Machine Learning Reading Roadmap

A reading structure for this repo, starting from zero. The goal is to
understand machine learning and its mathematics well enough to build large
language models and to secure them. AI security is the destination; everything
before it is what you need to understand the attacks and defences properly.

## Is the collection enough?

- **Maths and classical ML:** nearly. The core books are here. Real analysis,
  statistics and information theory are missing.
- **Deep learning and LLMs:** a good start. Dive into Deep Learning covers the
  ground, but several foundational papers are missing.
- **AI security:** no. There is nothing in the repo on it yet. This is the
  largest gap, and the reading list is in [What is missing](#what-is-missing).

## How to tackle it

- **Run two tracks side by side.** A maths track (read, do exercises, prove
  things) and a build track (implement what you read in Python). A year of
  maths with no ML is the usual way people give up.
- **One main book per topic.** Each phase names a main book. The others are
  companions to open when the main one is unclear, not books to read in full.
- **Do the exercises.** For LADR, Blitzstein and the analysis book, the
  exercises are where the learning happens.
- **Read papers late.** Each paper is placed in the phase where you will have
  the background for it. Read the abstract, figures and conclusion first, then
  the full text.
- **Pure maths runs in the background.** LADR and real analysis are slow.
  Give them a fixed share of each week from Phase 1 onward and do not wait for
  them to finish before moving on.

Phases 0–2 are roughly the first year at 10–15 hours a week. That is a rough
guide, not a schedule.

## The phases

### Phase 0: Prerequisites

Nothing in the repo covers these. Skip any you already have.

| Topic | What to use |
|---|---|
| Python, NumPy | Any introductory course, then NumPy's own tutorial |
| Single-variable calculus | Any standard calculus text or course |
| Reading and writing proofs | *Book of Proof* (Hammack), free online |

### Phase 1: Mathematical foundations

MML is the spine. Read its chapter last in each row, as the summary that ties
the topic to ML.

| # | Topic | Main reading | Companion |
|---|---|---|---|
| 1 | Vectors and matrices | VMLS ch. 1–11 | MML ch. 2 |
| 2 | Geometry and decompositions | MML ch. 3–4 | LADR ch. 6–7 for the proofs |
| 3 | Multivariable calculus | Vector Calculus (partial derivatives, gradients, chain rule), then MML ch. 5 | None |
| 4 | Probability | Blitzstein ch. 1–10, then MML ch. 6 | None |
| 5 | Optimization basics | MML ch. 7 | None |

Background track, started here and continued through later phases:

- **LADR ch. 1–3, then 5–7.** Proof-based linear algebra. Start it after
  step 1, when you already know what the objects are.
- **Real analysis** (not in repo). Start it after LADR ch. 3.

### Phase 2: Classical machine learning

| # | Topic | Main reading | Companion | Paper |
|---|---|---|---|---|
| 6 | What learning means, linear regression | ISLR ch. 2–3, MML ch. 8–9 | VMLS ch. 12–13, 15 | None |
| 7 | Classification, resampling, regularization | ISLR ch. 4–6 | VMLS ch. 14 | None |
| 8 | Trees and ensembles | ISLR ch. 8 | None | Random Forests, then XGBoost |
| 9 | Support vector machines | ISLR ch. 9, MML ch. 12 | Boyd ch. 5 (duality) | Support-Vector Networks |
| 10 | PCA, clustering, mixture models | ISLR ch. 12, MML ch. 10–11 | VMLS ch. 4 | None |

ISLR's labs are in R. The same authors publish a Python edition (ISLP), free
on their site, with identical theory chapters.

### Phase 3: Deep learning

Dive into Deep Learning (d2l) is the main book. Run every code cell and change
things to see what breaks.

| # | Topic | d2l chapters | Paper |
|---|---|---|---|
| 11 | Basics | Preliminaries, linear networks, multilayer perceptrons, builders' guide | Dropout |
| 12 | Training | Optimization algorithms | Understanding Batch Normalization, after the original Batch Normalization paper (not in repo) |
| 13 | Convolutional networks | CNNs, modern CNNs | AlexNet, then ResNet |
| 14 | Sequence models | RNNs, modern RNNs | None |

Build: a small neural network with backpropagation written by hand, with no
deep learning library.

### Phase 4: Transformers and LLMs

| # | Topic | Reading |
|---|---|---|
| 15 | Attention and transformers | d2l: attention mechanisms and transformers; then Attention Is All You Need |
| 16 | Pretraining | d2l: NLP pretraining; then BERT and GPT-2 (not in repo) |
| 17 | Scale | GPT-3, then Scaling Laws for Neural Language Models |
| 18 | Alignment and fine-tuning | InstructGPT, then LoRA |
| 19 | Transformers in vision | The original ViT paper (not in repo), then Not All Images Are Worth 16x16 Words |

Build: a small GPT trained from scratch on a text file, then fine-tune an
open model with LoRA.

### Phase 5: AI security

All reading for this phase is in [What is missing](#what-is-missing). The
order is:

1. Adversarial examples and robustness
2. Poisoning and backdoors
3. Privacy and model extraction
4. LLM attacks: jailbreaks, prompt injection, training-data extraction
5. Frameworks and threat modelling

Read alongside: Boyd ch. 2–5 and 9, and Nocedal & Wright ch. 2–3 and 6–7. Most
attacks are optimization problems (find the smallest change to the input that
flips the output), so this is where the optimization books pay off.

Build: reproduce one attack from each of the first four groups against a
model you trained yourself.

## The books and papers in the repo

| Short name | Title | Location |
|---|---|---|
| MML | Mathematics for Machine Learning | [referneces/mml-book.pdf](referneces/mml-book.pdf) |
| ISLR | An Introduction to Statistical Learning, 2nd ed. | [referneces/](referneces/) |
| VMLS | Introduction to Applied Linear Algebra | [linear algebra/vmls.pdf](linear%20algebra/vmls.pdf) |
| LADR | Linear Algebra Done Right, 4th ed. | [linear algebra/LADR4e.pdf](linear%20algebra/LADR4e.pdf) |
| Vector Calculus | Vector Calculus | [vector calculus/VectorCalculus.pdf](vector%20calculus/VectorCalculus.pdf) |
| Blitzstein | Introduction to Probability | [probability/](probability/) |
| Boyd | Convex Optimization | [alalytical geometry/bv_cvxbook.pdf](alalytical%20geometry/bv_cvxbook.pdf) |
| Nocedal & Wright | Numerical Optimization, 2nd ed. | [numerical optimization/](numerical%20optimization/) |
| d2l | Dive into Deep Learning | [deep learning/d2l-en.pdf](deep%20learning/d2l-en.pdf) |
| Morton & Mayers | Numerical Solution of Partial Differential Equations | [vector calculus/](vector%20calculus/) |

Morton & Mayers is not on this path and can be skipped.

| Paper | Location |
|---|---|
| Random Forests (Breiman, 2001) | [Classification and classical methods/](Classification%20and%20classical%20methods/) |
| XGBoost (Chen, Guestrin, 2016) | [Classification and classical methods/](Classification%20and%20classical%20methods/) |
| Support-Vector Networks (Cortes, Vapnik, 1995) | [Classification and classical methods/](Classification%20and%20classical%20methods/) |
| Dropout (Srivastava et al., 2014) | [Training techniques/](Training%20techniques/) |
| Understanding Batch Normalization (2018) | [Training techniques/](Training%20techniques/) |
| AlexNet (2012) | [computer vision/](computer%20vision/) |
| ResNet (2016) | [computer vision/](computer%20vision/) |
| Not All Images Are Worth 16x16 Words (2021) | [computer vision/](computer%20vision/) |
| Attention Is All You Need (2017) | [LLM/](LLM/) |
| GPT-3: Language Models are Few-Shot Learners (2020) | [LLM/](LLM/) |
| Scaling Laws for Neural Language Models (2020) | [LLM/](LLM/) |
| LoRA (2021) | [LLM/](LLM/) |
| InstructGPT: Training Language Models to Follow Instructions with Human Feedback (2022) | [LLM/](LLM/) |

## What is missing

### Maths

| Gap | Suggested book | Why |
|---|---|---|
| Real analysis | *Understanding Analysis* (Abbott) | The rigorous basis of calculus, and the entry point to pure maths |
| Statistics | *All of Statistics* (Wasserman) | Blitzstein covers probability, not estimation or hypothesis testing |
| Information theory | *Information Theory, Inference, and Learning Algorithms* (MacKay), free online | Entropy, cross-entropy and KL divergence are the language of LLM training |

### Deep learning and LLM papers

- Learning Representations by Back-Propagating Errors (Rumelhart, Hinton, Williams, 1986)
- Adam: A Method for Stochastic Optimization (Kingma, Ba, 2014)
- Batch Normalization (Ioffe, Szegedy, 2015). The paper in the repo is a later analysis of it.
- Layer Normalization (Ba, Kiros, Hinton, 2016)
- Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., 2014)
- BERT (Devlin et al., 2018)
- GPT-2: Language Models are Unsupervised Multitask Learners (Radford et al., 2019)
- An Image Is Worth 16x16 Words (Dosovitskiy et al., 2020). This is the original ViT paper; the one in the repo is a follow-up with a similar title.

### AI security

Adversarial examples and robustness:

- Intriguing Properties of Neural Networks (Szegedy et al., 2013)
- Explaining and Harnessing Adversarial Examples (Goodfellow et al., 2014)
- Towards Evaluating the Robustness of Neural Networks (Carlini, Wagner, 2017)
- Towards Deep Learning Models Resistant to Adversarial Attacks (Madry et al., 2017)
- Obfuscated Gradients Give a False Sense of Security (Athalye, Carlini, Wagner, 2018)

Poisoning and backdoors:

- BadNets (Gu et al., 2017)
- Poisoning Web-Scale Training Datasets is Practical (Carlini et al., 2023)
- Sleeper Agents (Hubinger et al., 2024)

Privacy and model extraction:

- Stealing Machine Learning Models via Prediction APIs (Tramèr et al., 2016)
- Deep Learning with Differential Privacy (Abadi et al., 2016)
- Membership Inference Attacks Against Machine Learning Models (Shokri et al., 2017)
- Extracting Training Data from Large Language Models (Carlini et al., 2021)

LLM attacks:

- Universal Adversarial Triggers for Attacking and Analyzing NLP (Wallace et al., 2019)
- Ignore Previous Prompt: Attack Techniques for Language Models (Perez, Ribeiro, 2022)
- Not What You've Signed Up For: Indirect Prompt Injection (Greshake et al., 2023)
- Universal and Transferable Adversarial Attacks on Aligned Language Models (Zou et al., 2023)
- Stealing Part of a Production Language Model (Carlini et al., 2024)

Frameworks and background:

- OWASP Top 10 for LLM Applications
- MITRE ATLAS
- NIST AI 100-2: Adversarial Machine Learning, a Taxonomy and Terminology
- *Security Engineering* (Ross Anderson), for the general security mindset
