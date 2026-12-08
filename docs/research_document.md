# D2AR implementation audit

The audit used [revision aebb3e8](https://github.com/Pavitrakus/d2ar-hindi/tree/aebb3e8ea5260e60d650cbed12f23be5bd42078a). It inspected configuration, data loading, evaluation, model wrappers, adaptation utilities, reporting, and tracked artifact history. The repository refs, GitHub releases, and Actions artifacts consulted contained no run-level predictions or metrics. Runs on external systems may exist. The audit and subsequent code changes used static inspection and did not launch inference, training, or benchmark jobs.

## Conditions in the registry

| Condition | Evidence at the audited revision | Treatment after the cleanup |
| --- | --- | --- |
| Zero-shot | Task template reaches each wrapper | Enabled on the selected generation paths |
| Few-shot | Same route with up to five embedded demonstrations | Enabled on the selected generation paths |
| Fine-tuning | Standalone routines exist. The runner uses zero-shot prompts with the loaded base model. | Runner rejects the condition |
| Retrieval-augmented generation | A separate retrieval utility exists. The runner never builds or queries an index. | Runner rejects the condition |
| Multi-step prompting | The runner uses zero-shot prompts and a single inference call. | Runner rejects the condition |

## Model roster

| Entry | Role | Integration status |
| --- | --- | --- |
| LLaDA 8B Instruct | Masked diffusion checkpoint | Enabled with a local progressive unmasking sampler and the checkpoint's mask token |
| Llama 3 8B Instruct | Causal decoder | Enabled through the Transformers generation interface |
| Gemma 2 9B IT | Causal decoder | Enabled through the Transformers generation interface |
| Mistral 7B Instruct v0.3 | Causal decoder | Enabled through the Transformers generation interface |
| IndicBERT v2 | Masked encoder diagnostic | Enabled through iterative mask filling. Analyze separately from causal decoders. |
| SEDD | Discrete score-based diffusion | Held for checkpoint and sampler conformance. The legacy fallback constructed an untrained encoder. |
| D3PM | Structured discrete diffusion | Prototype. The wrapper constructs a local model and does not load the configured checkpoint. |
| Diffusion-LM | Continuous embedding diffusion | Prototype. The wrapper constructs a local model and does not load the configured checkpoint. |

## Findings and corrections

- **Condition identity.** The legacy runner could write the same zero-shot execution under three different adaptation labels. The public runner rejects those labels and checks cell eligibility before resuming existing artifacts.
- **Data identity.** Loading or mapping errors formerly fell back to small embedded fixtures. The evaluation path now requires the configured dataset and validates extracted pairs. Two legal tasks remain gated. The legacy evaluator's uppercase substring matching could map blank or unknown predictions to the first class while retaining unmatched gold strings. A legal evaluation requires explicit outcome mapping on both sides and a reported invalid-output rate.
- **Checkpoint identity.** In the old LLaDA path, exceptions could replace the checkpoint with a randomly initialized local backbone. The runner now surfaces load failures. The official configuration declares mask token ID `126336`, which replaces the old hard-coded fallback.
- **Metric identity.** The standard ROUGE tokenizer discarded Devanagari letters and marks. The updated tokenizer uses case-folded NFC text and groups letters, combining marks, and numerals. Reports now look up the configured task metric. Figures plot tasks separately and omit unavailable scores. The generation evaluator omits the legacy perplexity proxy, which could be a function of output length.
- **Artifact identity.** A raw artifact and metric artifact now share an identifier. Resume checks their pairing, schema, requested configuration, and pinned data revision. Model revisions and the runtime environment still need a run manifest.

## Evidence required for a model comparison

A publishable empirical run should preserve a manifest with the source commit, dataset and checkpoint revisions, task split and ordered example IDs, prompt and demonstration IDs, metric versions and BLEU signature, random seeds, runtime and hardware, decoder settings, and a list of missing cells with reasons. Report each task independently and account for differences in tokenizer fertility, context truncation, output length, and decoding budgets. Record the number of examples that actually reached the scorer.

For legacy artifacts, preserve the originals and inspect both predictions and provenance before trusting a summary. A directory name or a pre-existing aggregate is insufficient to distinguish alternate conditions, data fixtures, and substituted weights. Keep raw legal documents and identifying material out of public release bundles. See [dataset documentation](dataset_descriptions.md).
