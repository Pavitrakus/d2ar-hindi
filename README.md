# D2AR: Designing and Auditing a Benchmark for Diffusion and Autoregressive Models in Hindi

D2AR is a research prototype for comparing how diffusion and autoregressive language models handle Hindi translation, summarization, and proposed legal-document tasks. The protocol tracks the data split, prompt, checkpoint, and scoring method that each comparison depends on.

[Read the illustrated technical report (PDF)](https://pavitrakus.github.io/d2ar-hindi/D2AR-technical-report.pdf) · [View the PDF on GitHub](docs/D2AR-technical-report.pdf)

**Project status.** The repository contains the evaluation design and implementation. The audit found no saved predictions or metrics in the repository history, GitHub releases, or Actions artifacts. The project currently reports implementation findings. [Read the audit and evidence inventory](docs/research_document.md).

## Evaluation scope

| Task | Intended resource | Primary metric | Runner status |
| --- | --- | --- | --- |
| English-to-Hindi translation | IIT Bombay English–Hindi Parallel Corpus | SacreBLEU with `intl` tokenization | Enabled for prompting |
| Hindi news summarization | Hindi XL-Sum | ROUGE-1 F1 with Unicode-aware tokenization | Enabled for prompting |
| Hindi bail outcome classification | Hindi Legal Documents Corpus (HLDC) | Macro-F1 | Requires a verified split and label mapping |
| Hindi case disposition classification | Dataset and label mapping to be established | Macro-F1 | Proposed task |

The design registers eight model entries, four tasks, and five conditions, for a nominal 160-cell grid. The default runner selects 20 candidate cells: two generation tasks, zero-shot and few-shot prompting, and five checkpoint-backed entries (LLaDA, Llama 3, Gemma 2, Mistral, and IndicBERT v2). IndicBERT is a masked encoder used as a separate diagnostic baseline. SEDD, D3PM and Diffusion-LM require checkpoint or sampler integration review. Fine-tuning, retrieval, and multi-step prompting are research extensions. [Model and condition details](docs/research_document.md) · [Data provenance and access](docs/dataset_descriptions.md)

## Working with the code

Use a Python environment with PyTorch and dependencies in [requirements.txt](requirements.txt). The default device is CUDA. Access to some checkpoints requires accepting their terms on Hugging Face and authenticating. Set environment variables in your shell or use the Hugging Face credential helper. The template in [.env.example](.env.example) lists the relevant variables.

```bash
git clone https://github.com/Pavitrakus/d2ar-hindi.git
cd d2ar-hindi
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To select an individual condition or a subset of the matrix, use the examples below. Both entry points fetch the selected resources and perform inference when executed.

```bash
python -m experiments.run_experiment --model llada --task translation --pipeline zero_shot
python -m experiments.run_all_experiments --models llada llama --tasks translation summary --steps zero_shot few_shot
```

A completed cell writes `raw_output.json` and `metrics.json` under `results/raw/<task>/<model>/<condition>/`. The batch summary lists each task's primary metric and uses a dash for unavailable cells. Resume requires matching run configuration and paired artifact identifiers. Archive older results before replacing a cell. For checkpoint and dataset revisions, environment details, and an approved release manifest, see the [audit](docs/research_document.md).

## Credit and reuse

**Project contributors** · Aditya Bhatia, Tanish Anand, and Pavitra Kushwaha.

For citations, use the project title and the specific Git commit examined. Dependencies, checkpoints, and datasets carry their own terms. See the [dataset sources and access notes](docs/dataset_descriptions.md).
