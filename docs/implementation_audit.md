# D2AR implementation audit

D2AR's original [design and runner](https://github.com/Pavitrakus/d2ar-hindi/tree/aebb3e8ea5260e60d650cbed12f23be5bd42078a) register 160 configurations. The priority matrix registers 80. This audit used static inspection of that commit. Available Git refs, releases, and Actions artifacts did not contain saved predictions or metric files. Results held on another system were outside the audit.

| Area | Finding |
| --- | --- |
| Adaptation | Zero-shot and few-shot reach distinct prompt paths. Fine-tuning, retrieval, and agentic labels reach the zero-shot path. Fine-tuning and retrieval utilities exist outside that entry point. |
| Data | The loader can substitute embedded samples on download or mapping errors. The legal evaluation requires verification of the actual split, label IDs, and the absence of outcome text in inputs. |
| Models | SEDD and LLaDA can substitute a locally initialized model after a load failure. The D3PM and Diffusion-LM wrappers construct local prototypes. LLaDA's fallback mask ID should be checked against the official checkpoint configuration. |
| Metrics | The original ROUGE tokenizer strips Devanagari characters. The legal evaluator maps predictions and references differently. The batch report and figures can conceal missing values or select a metric by order. |

Before interpreting a run, preserve the source commit, actual checkpoint and dataset revisions, ordered evaluation examples, expected condition, prompts, metric version, raw predictions, and runtime details. Report each task independently and retain missing or failed cells. Keep identifiable legal inputs out of publicly shared artifacts.
