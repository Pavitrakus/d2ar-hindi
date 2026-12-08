# Datasets and task interfaces

| Resource | Task | Interface in D2AR |
| --- | --- | --- |
| [IIT Bombay English–Hindi Parallel Corpus](https://aclanthology.org/L18-1548/) | English-to-Hindi translation | The generation runner requests the `test` split of [`cfilt/iitb-english-hindi`](https://huggingface.co/datasets/cfilt/iitb-english-hindi) and extracts English and Hindi text from the `translation` field. |
| [XL-Sum](https://aclanthology.org/2021.findings-acl.413/) | Hindi news summarization | The loader requests the `test` split of the Hindi configuration in [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum) and extracts `text` and `summary`. |
| [Hindi Legal Documents Corpus](https://aclanthology.org/2022.findings-acl.278/) | Hindi bail outcome classification | The [official release](https://github.com/Exploration-Lab/HLDC) documents a bail-prediction resource. Verify the adapter and label mapping before interpreting scores. |
| [IndianBailJudgments-1200](https://arxiv.org/abs/2507.02506) | Potential resource for bail research | This is a separate resource about bail orders. The legacy configuration lists it as an alternative, while the loader follows the primary dataset only. |

The proposed case-disposition task requires a documented source for its three labels (convicted, acquitted, and remanded). Bail status supplies a different target. The original loader can substitute built-in examples after a load failure, so verify the actual input source before interpreting any results.

The generation runner uses the first requested rows in the upstream split order. This selection is a pilot convenience sample. Maintain an example manifest and verify current terms on the upstream dataset pages before redistribution. For legal evaluation, establish that test inputs exclude outcome-bearing passages and near-duplicate documents from any adaptation pool. Keep court text and identifiers out of public artifacts unless the release has an explicit basis for including them.
