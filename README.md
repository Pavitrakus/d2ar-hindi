# D2AR: Diffusion versus Autoregressive Language Models for Hindi NLP

**Research team** · Aditya Bhatia, Tanish Anand, and Pavitra Kushwaha

D2AR benchmarks text diffusion and autoregressive models on Hindi translation, Hindi summarization, and Hindi legal NLP. The original benchmark registers **8 model entries × 4 tasks × 5 adaptation conditions = 160 configurations**, with an **80-configuration priority matrix** for SEDD, LLaDA, LLaMA 3, and Gemma 2.

[Experiment matrix](#experiment-matrix) · [Run the benchmark](#running-experiments) · [Output files](#results) · [Illustrated paper (PDF)](https://pavitrakus.github.io/d2ar-hindi/D2AR-technical-report.pdf)

The registered matrix describes the intended comparison. Zero-shot and few-shot reach different prompt paths in the current runner. The fine-tuning, retrieval, and agentic condition labels are registered, but their corresponding interventions still need to be connected to the runner before interpreting those cells as adaptation results. [Implementation audit](docs/implementation_audit.md)

## Research questions

> Can text diffusion models match or outperform autoregressive models on Hindi NLP tasks, and under what conditions does each paradigm excel?

The benchmark is designed to answer four specific questions:

1. **Paradigm-level gap.** Does either paradigm dominate on average across the task suite, or does the winner depend on task structure?
2. **Task structure.** Does the bidirectional, globally conditioned objective of diffusion models confer an advantage on tasks where full-context reasoning matters, such as legal classification over long documents, relative to left-to-right decoding?
3. **Adaptation dynamics.** How much does each adaptation stage (prompting, fine-tuning, retrieval, agentic scaffolding) close the gap between paradigms?
4. **Efficiency.** What is the latency and compute trade-off of multi-pass denoising against single-pass autoregressive decoding at comparable quality?

## Benchmark design

- Compare four diffusion model families with three causal decoders and an IndicBERT masked-encoder baseline.
- Cover two generation tasks and two legal classification tasks through a shared model and metrics interface.
- Register an adaptation matrix for prompting, fine-tuning, retrieval, and multi-step inference.
- Emit predictions and task metrics for a selected cell. The batch runner aggregates available results and produces figures.

## Models under study

The diffusion set spans discrete score-based, masking, structured discrete, and continuous formulations. The baseline set covers three causal decoders and a Hindi-capable masked encoder. Model size, tokenizer, checkpoint provenance, and instruction tuning affect the interpretation of comparisons.

| Model | Paradigm | Parameters | Context | Mechanism |
|---|---|---|---|---|
| SEDD | discrete diffusion | ~350M | 1024 | Score-entropy ratio estimation, log-linear schedule, 64 denoising steps |
| LLaDA | masking diffusion | 8B | 4096 | Confidence-based progressive unmasking, 64 denoising steps |
| D3PM | discrete diffusion | ~110M | 256 | Structured absorbing-state transitions, cosine beta schedule, 100 steps |
| Diffusion-LM | continuous diffusion | ~100M | 128 | Gaussian noise in embedding space, 200 steps, nearest-token rounding |
| LLaMA 3 8B Instruct | autoregressive | 8B | 8192 | Causal decoding with grouped-query attention |
| Gemma 2 9B Instruct | autoregressive | 9B | 8192 | Causal decoding with alternating local and global attention |
| Mistral 7B Instruct v0.3 | autoregressive | 7B | 32768 | Causal decoding with sliding-window attention |
| IndicBERT v2 | masked LM | 278M | 512 | Masked-language pretraining over Indian languages (AI4Bharat) |

### Diffusion language models

**SEDD (Score Entropy Discrete Diffusion).** SEDD learns discrete diffusion by estimating the ratios of the data distribution rather than the conventional denoising probabilities, using a score-entropy training objective (Lou et al., 2024). Generation starts from a fully noised sequence and iteratively refines it by predicting discrete score functions at 64 steps under a log-linear noise schedule. SEDD was the first discrete diffusion model to outperform GPT-2 on language modeling perplexity. The wrapper attempts to load the configured checkpoint and falls back to a locally initialized encoder on load errors. Check the actual checkpoint and sampler before comparing scores.

**LLaDA (Large Language Diffusion with mAsking).** LLaDA trains an 8B-parameter Transformer under a masking-based diffusion objective: a forward process randomly masks tokens, and the reverse process predicts masked tokens in parallel, unmasking the highest-confidence positions at each step (Nie et al., 2025). LLaDA reports competitiveness with LLaMA 3 8B on general, math, and code benchmarks and has a wrapper with optional 4-bit NF4 loading and a local progressive unmasking sampler.

**D3PM (Structured Denoising Diffusion Models in Discrete State-Spaces).** D3PM generalizes Gaussian diffusion to categorical token spaces by defining structured Markov transition matrices for the corruption process (Austin et al., 2021). This work is the bridge between diffusion and masked language models, since the absorbing-state transition recovers masked token prediction as a special case. The prototype wrapper constructs a local model and applies absorbing-state transitions with a cosine beta schedule. Its configured checkpoint requires integration.

**Diffusion-LM.** Diffusion-LM operates in continuous embedding space: Gaussian noise is added to word embeddings, a Transformer denoiser predicts the noise, and the denoised vectors are rounded to the nearest vocabulary token by cosine similarity (Li et al., 2022). The current wrapper constructs a local prototype. Its configured checkpoint requires integration.

### Causal and masked-encoder baselines

**LLaMA 3 8B Instruct** (Meta AI) is a causal decoder with grouped-query attention and an 8K context, selected as the flagship open autoregressive model. **Gemma 2 9B Instruct** (Google DeepMind) alternates local sliding-window and global attention every other layer and is trained with distillation from a larger model; it performs well on Indic languages. **Mistral 7B Instruct v0.3** (Mistral AI) uses sliding-window attention with a 32K context. **IndicBERT v2** (AI4Bharat) is a 278M-parameter masked language model pretrained on Indian languages through the IndicNLPSuite effort and serves as the Indic-specific encoder baseline. The three decoder-only models are served through the Transformers causal-LM path with NF4 4-bit quantization; IndicBERT is served as a masked LM with cloze-style scoring.

## Tasks and datasets

| # | Task | Task type | Dataset | Primary metric |
|---|---|---|---|---|
| 1 | English to Hindi translation | sequence-to-sequence | IIT Bombay English-Hindi Parallel Corpus | BLEU |
| 2 | Hindi abstractive summarization | text generation | XL-Sum (Hindi) | ROUGE-1 |
| 3 | Bail prediction | binary classification | HLDC | macro F1 |
| 4 | Judge verdict prediction | multi-class classification | Proposed; verified source needed | macro F1 |

**English to Hindi translation.** The IIT Bombay English-Hindi parallel corpus provides roughly 1.49 million sentence pairs collected from news, Wikipedia, and government sources (Kunchukuttan et al., 2018). Evaluation uses the reference-level protocol with BLEU, chrF, BERTScore, COMET, and TER as the declared metric set. Samanantar (Ramesh et al., 2022) and OPUS-100 are available as backup sources.

**Hindi abstractive summarization.** The Hindi split of XL-Sum (Hasan et al., 2021), roughly 12,000 BBC Hindi news articles with reference summaries, is the primary source, with ILSUM and IndicSentenceSummarization as alternatives. The declared metric set is ROUGE-1, ROUGE-2, ROUGE-L, BERTScore, and BLEU.

**Bail prediction.** The Hindi Legal Documents Corpus (HLDC) contains over 900,000 legal documents from district courts in Uttar Pradesh (Kapoor et al., 2022). The bail task uses the labeled subset and distinguishes bail granted from bail rejected. Macro-F1 is the primary metric.

**Judge verdict prediction.** The configured task uses a three-way label space (convicted, acquitted, remanded). The runner points to HLDC and lists supplemental bail datasets as alternatives. A verified case-disposition dataset and mapping are required for a defensible verdict benchmark. [Dataset details](docs/dataset_descriptions.md)

For Hindi generation, character-level and embedding-based metrics complement word overlap. Legal documents raise additional concerns around long inputs, code-mixing, and passages that reveal the decision.

## Evaluation framework

**Generation.** The runner computes BLEU, chrF, BERTScore, and a reference-model perplexity statistic with a fallback estimator. Summarization adds ROUGE-1/2/L. The audit documents the default ROUGE tokenizer's treatment of Devanagari and the need to distinguish measured perplexity from the fallback.

**Classification.** The evaluator computes accuracy, macro and weighted F1, macro precision and recall, and a confusion matrix. For legal comparisons, verify the dataset split and normalize both reference and predicted labels to the same outcome IDs. [Implementation audit](docs/implementation_audit.md)

## Adaptation pipeline

| Condition | Purpose | Execution path |
| --- | --- | --- |
| Zero-shot | Measure instruction-following without demonstrations | Task prompt reaches the wrapper |
| Few-shot | Measure the effect of in-context demonstrations | Built-in demonstrations are prepended |
| Fine-tuning | Measure the contribution of supervised adaptation | Standalone LoRA/QLoRA and denoising utilities exist; the batch condition currently uses the zero-shot path |
| Retrieval | Measure the contribution of retrieved context | A separate multilingual embedding and FAISS utility exists; the batch condition currently uses the zero-shot path |
| Agentic prompting | Measure multi-step prompting and refinement | Reserved condition; the batch condition currently uses the zero-shot path |

The original LoRA configuration specifies rank 16, alpha 32, dropout 0.05, and a learning rate of 2e-4. The retrieval configuration specifies chunks of 512 tokens, an overlap of 50, and top-k 5. [Research design notes](docs/research_document.md)

## Experiment matrix

The full matrix is 8 models x 4 tasks x 5 stages, 160 cells. A priority matrix reduces the first pass to the four headline models, SEDD, LLaDA, LLaMA 3, and Gemma 2, across all tasks and stages (80 cells), so that results for the strongest representatives of each paradigm are available early. The batch runner skips completed cells on resume, isolates per-cell failures, and writes aggregated results, a cross-tabulated comparison report, and figures (model-by-task heatmaps, grouped bar charts, and per-task pipeline progression plots) into `results/`.

## Results

Each cell writes `results/raw/<task>/<model>/<stage>/raw_output.json` and `metrics.json`. The batch runner writes the comparison report and aggregated results to `results/metrics/aggregated/` and plots to `results/figures/`. These are output locations for existing or future runs. The public repository's tracked history, releases, and Actions artifacts inspected for the paper contained no archived prediction or metric files.

## Quick start

### Requirements

- Python 3.10+
- CUDA 11.8+ or 12.1+
- A GPU with 24 GB or more VRAM for the 8B-class models under 4-bit quantization (an A100/H100-class node is recommended for fine-tuning)
- A Hugging Face account with access accepted for gated checkpoints (LLaMA 3, Gemma 2)

### Installation

```bash
git clone https://github.com/Pavitrakus/d2ar-hindi.git
cd d2ar-hindi

python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

Set `HF_TOKEN` in your shell for gated checkpoints or authenticate with Hugging Face. The [environment template](.env.example) lists relevant variables.

### Running experiments

Run a single experiment (one model, one task, one stage):

```bash
python experiments/run_experiment.py \
    --model llama \
    --task hindi_translation \
    --pipeline zero_shot
```

Run the priority matrix (SEDD, LLaDA, LLaMA, Gemma across all tasks and stages):

```bash
python experiments/run_all_experiments.py --priority-only
```

Run the full 160-cell matrix:

```bash
python experiments/run_all_experiments.py --full
```

Target a custom subset:

```bash
python experiments/run_all_experiments.py \
    --models sedd mistral \
    --tasks bail translation \
    --steps zero_shot few_shot
```

Both runners accept `--num_samples` and `--device`. The single-cell runner also accepts `--max_new_tokens`, `--temperature`, and `--no-4bit`. The batch runner accepts `--no-resume` to replace existing per-cell outputs.

## Project structure

```
config/                  # experiment taxonomy and per-model, per-task configuration
  base_config.py         #   ModelName, TaskName, PipelineStep enums; ExperimentConfig
  model_configs.py       #   Hugging Face IDs, LoRA targets, generation defaults per model
  task_configs.py        #   datasets, prompts, few-shot exemplars, metric sets per task
src/
  models/
    base_model.py        # unified BaseModel interface, GenerationOutput / ClassificationOutput
    diffusion/           # SEDD, LLaDA, D3PM, Diffusion-LM wrappers
    autoregressive/      # LLaMA, Gemma, Mistral, IndicBERT wrappers
  pipelines/
    fine_tuning.py       # LoRA / QLoRA for decoders, custom denoising loop for diffusion
  evaluation/
    metrics.py           # BLEU, chrF, ROUGE, BERTScore, perplexity, classification metrics
  rag/
    rag_chain.py         # multilingual embeddings, FAISS cosine index, prompt augmentation
  data/
    data_loader.py       # Hugging Face dataset loading with fallback sample data
  utils/
    visualization.py     # heatmaps, bar charts, radar charts, confusion matrices
experiments/
  run_experiment.py      # single-cell runner (model x task x stage)
  run_all_experiments.py # matrix runner, resume, aggregation, figures
docs/
  research_document.md   # full research document
  dataset_descriptions.md
  Execution_Guide_For_Debkanta.txt
requirements.txt
.env.example
```

The `results/` tree is created and populated at runtime under `results/raw/`, `results/metrics/`, and `results/figures/`.

## References

1. Lou, A., Meng, C., and Ermon, S. Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution. *ICML*, 2024. arXiv:2310.16834.
2. Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., and Li, C. Large Language Diffusion Models. 2025. arXiv:2502.09992.
3. Austin, J., Johnson, D., Ho, J., Simonyan, K., and van den Berg, E. Structured Denoising Diffusion Models in Discrete State-Spaces. *NeurIPS*, 2021. arXiv:2107.03006.
4. Li, X. L., Thickstun, J., Gulrajani, I., Liang, P., and Hashimoto, T. B. Diffusion-LM Improves Controllable Text Generation. *NeurIPS*, 2022. arXiv:2205.14217.
5. Touvron, H., et al. The Llama 3 Herd of Models. 2024. arXiv:2407.21783.
6. Gemma Team. Gemma 2: Improving Open Language Models at a Practical Size. 2024. arXiv:2408.00118.
7. Jiang, A. Q., et al. Mistral 7B. 2023. arXiv:2310.06825.
8. Doddapaneni, S., et al. Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages. *ACL*, 2023.
9. Kapoor, A., et al. HLDC: Hindi Legal Documents Corpus. Exploration Lab, IIT Kanpur, 2022.
10. Deshmukh, S. and Kamble, P. IndianBailJudgments-1200: A Multi-Attribute Dataset for Legal NLP on Indian Bail Orders. 2025. arXiv:2507.02506.
11. Kunchukuttan, A., Mehta, P., and Bhattacharyya, P. The IIT Bombay English-Hindi Parallel Corpus. *LREC*, 2018.
12. Hasan, T., et al. XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages. *ACL*, 2021.
13. Ramesh, G., et al. Samanantar: The Largest Publicly Available Parallel Corpora Collection for 11 Indic Languages. *TACL*, 2022.

## Citation

Bhatia, Aditya, Tanish Anand, and Pavitra Kushwaha (2026). *D2AR: Designing and Auditing a Benchmark for Diffusion and Autoregressive Models in Hindi*. Technical report. [Open PDF](https://pavitrakus.github.io/d2ar-hindi/D2AR-technical-report.pdf)

## License and acknowledgements

This repository is released for academic research purposes. The base models and datasets retain their respective licenses; please verify access terms for the gated checkpoints (LLaMA 3, Gemma 2) and the HLDC corpus before use.

The benchmark builds on the work of the authors of SEDD (Stanford), LLaDA (Renmin University of China), D3PM (Google Research), Diffusion-LM (Stanford), LLaMA (Meta AI), Gemma (Google DeepMind), Mistral (Mistral AI), and IndicBERT (AI4Bharat), and on the IIT Bombay parallel corpus (CFILT), the Hindi Legal Documents Corpus (Exploration Lab), and XL-Sum (BBC Hindi). Compute was provided by the research infrastructure at IIT Kanpur.
