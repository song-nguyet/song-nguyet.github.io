# Preregistration Template

Use one copy per confirmatory study. Mark all fields before evaluating the confirmatory test set. If a field cannot be fixed in advance, state why and label the affected analysis exploratory.

## A. Identity and scope

- Study ID / version:
- Repository and claim IDs:
- Owner and independent reviewers:
- Preregistration timestamp / immutable commit:
- Confirmatory, pilot, or exploratory:
- Intended claim scope and explicit non-claims:

## B. Question and hypotheses

- Research question:
- Primary hypothesis, direction, and practical-effect threshold:
- Secondary hypotheses and thresholds:
- Null / negative interpretation:
- Stop rule:

## C. Data and split

- Task source or generator version:
- Task families and sample units:
- Train/dev/test split method and canonical hash:
- Lexical, relation, paraphrase, and compositional holdouts:
- Contamination / near-duplicate checks:
- Any hidden-set access, reveal rules, and custodian:
- Inclusion/exclusion rules fixed before evaluation:

## D. Models and systems

- Sender, receiver, and baseline model revisions:
- Tokenizers, hidden layers, precision, and runtime:
- Training / adapter data and access permissions:
- Hardware and software environment:
- Frozen hyperparameters and allowed tuning range:
- Random seeds and how seed count was selected:

## E. Controls and matched resources

List each baseline and what it controls for. Include, when relevant:

- Text / CoT at matched model-call and communication budgets:
- Raw transfer, embedding relay, Procrustes / orthogonal map:
- K=1 and multi-slot; repeated K=1 at equal bytes:
- Zero sender, random sender, permutation / shuffle controls:
- Compute, bytes, latency, memory, energy, training-data parity:
- Threat-model controls for security experiments:

## F. Outcomes

- Primary metric and exact implementation:
- Secondary metrics:
- Practical-effect threshold and rationale:
- Calibration / uncertainty metrics:
- Latency / payload / compute / energy metrics:
- Privacy or attack metrics and attacker capability:

## G. Sample size and analysis

- Pilot data used for power analysis (separate from confirmatory test):
- Target power, alpha, minimum effect, and sample-size calculation:
- Experimental unit and clustering levels (task family, model pair, seed):
- Confidence interval / bootstrap / permutation procedure:
- Multiple-testing correction:
- Missing runs, retries, convergence failures, and exclusions:
- Planned subgroup analyses:
- Exploratory analyses clearly separated from confirmatory ones:

## H. Reproducibility and artifacts

- One-command run:
- Source commit and file hashes:
- Model / data manifest and hashes:
- Expected report schema and artifact paths:
- Clean-room reproduction instructions:
- Independent implementation / replication plan:

## I. Deviations and decision

Complete only after the run, without overwriting the preregistration:

- Deviations and when discovered:
- Primary estimates, intervals, and adjusted p-values:
- Which criteria passed / failed:
- Outcome: supported, not supported, inconclusive, or implementation failure:
- Limits and scope of generalization:
- External reproduction status:
