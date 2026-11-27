# LoraRank

Predict the LoRA rank that fits a dataset, for Hugging Face causal LMs and Hugging Face datasets.

This follows Engram's [Predicting LoRA size for any dataset](https://engram.com/blog/lora-size) (November 2026). A dataset is measured in bits under the base model. That size is read off the capacity curve of the Linear modules the adapter will train. The result is the rank to put in a PEFT config, with LoRA alpha fixed at 256, the value used in the post.

```bash
pip install -e ".[dev]"
```

```bash
lorarank predict \
  --model Qwen/Qwen2.5-0.5B \
  --dataset openai/gsm8k \
  --dataset-config main \
  --prompt-column question \
  --response-column answer \
  --targets mlp \
  --max-samples 256
```

```python
from lorarank import predict_lora_rank

prediction = predict_lora_rank(
    "Qwen/Qwen2.5-0.5B",
    "openai/gsm8k",
    dataset_config="main",
    prompt_column="question",
    response_column="answer",
    targets="mlp",
    max_samples=256,
)
print(prediction.recommended_rank, prediction.rank)
```

`targets` accepts `all-linear`, `mlp`, `attention`, `v_proj`, `qv`, or a list of module suffixes such as `["q_proj", "v_proj"]`. Embeddings and `lm_head` are left frozen. GPT-2 `Conv1D` projections are included.

## What is computed

Dataset size is the negative log base 2 likelihood of the tokenized text:

```
bits(D) = -sum log2 p_theta(token | previous tokens)
```

Text longer than the window is split into consecutive windows and the window likelihoods are summed. The default window is the model context capped at 2048 tokens. A longer `--max-length` is a slightly tighter estimate. The post uses windows of 2M tokens after a YaRN extension; the same sum applies at whatever context you can run.

By default every token in the formatted dataset is scored, which is the post's definition of dataset size. `--completion-only` scores response tokens only, which is the quantity a standard supervised-finetuning loss asks the adapter to store.

Adapter capacity for one `m x n` matrix is the Marchenko-Pastur curve in Appendix A of the post:

```
C(r) = m*n / (2 ln 2) * (phi - sin(phi) cos(phi)) / pi
```

where `phi` is chosen so the rank formula in that appendix equals `r`. At full rank this is `m*n / (2 ln 2)` bits (about 378k bits for a 512 x 1024 value projection). At low rank it is about 1.32 to 1.40 bits per LoRA parameter. Capacities of the selected matrices are added, then inverted. `recommended_rank` is the smallest integer rank whose capacity covers the dataset. The report also lists a sweep from about `r/2` to `2r`. In the post, the measured rank is the smallest rank in that sweep that stores 95% of the dataset.

```bash
lorarank capacity --out 512 --in 1024 --rank 1
lorarank capacity --out 512 --in 1024 --bits 20000
```

## Multi-layer adapters

The closed form is exact for one matrix, and the post shows it matching training on a single value projection. Adapting many layers at once stores more than the sum, because the layers interact. On a 24-layer MLP LoRA the post measured about 2.5 times the additive theory. This package keeps the scale at 1, so the recommended rank is a conservative upper bound for a deep adapter.

After you train a few ranks on one dataset, fit a scale and reuse it for other datasets on the same model and the same target modules:

```python
from lorarank import fit_capacity_scale

scale = fit_capacity_scale(
    [(1, stored_at_rank_1), (4, stored_at_rank_4)],
    matrices,
)
```

Pass that value as `capacity_scale`. Stored bits are the drop in dataset bits from the base model to the trained adapter. `fit_training_curve` fits the post's log-logistic extrapolation, `bits_inf * T^c / (T^c + tau^c)`, when you have bits stored at several training steps and want the infinite-training capacity from a short run.

## Charts

The same quantities the post plots can be written to PNG. `capacity.png` is capacity against rank, with the low-rank line. `rank-vs-size.png` is the predicted rank against dataset size. `storage.png` is how much of a dataset each rank can hold before it plateaus at its theoretical capacity. `bits-per-parameter.png` is the drop from about 1.4 bits per parameter at low rank. `dataset-size.png` places the dataset among the 0.5, 1, 2, and 4 bits-per-token guides.

```bash
lorarank plot --matrix 512 1024 --bits 20000 --tokens 8000 --save figures
```

Repeat `--matrix OUT IN` for every adapted matrix. After a real measurement, `--plot` writes the same files:

```bash
lorarank predict --model Qwen/Qwen2.5-0.5B --dataset openai/gsm8k \
  --dataset-config main --prompt-column question --response-column answer \
  --targets v_proj --max-samples 256 --plot figures
```

`--measured-rank` draws the rank that actually fit the dataset, in orange, on top of the blue prediction. `plot_training` and `plot_conservation` take a training run's stored bits, and bits learned against bits forgotten.

## Column detection

A `messages` or `conversations` column is rendered with the tokenizer chat template. Otherwise a `text` column is scored as raw text. Otherwise the first known prompt/response pair is used (`question`/`answer`, `instruction`/`output`, `prompt`/`completion`, and a few others). Pass the column names when a dataset has several of these.

`--dataset json --data-files data.jsonl` loads a local file through `datasets.load_dataset`. `--extrapolate` scales a `--max-samples` measurement by the full split length.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from lorarank import predict_lora_rank

model_name = "Qwen/Qwen2.5-0.5B"
prediction = predict_lora_rank(
    model_name,
    "HuggingFaceH4/ultrachat_200k",
    split="train_sft",
    messages_column="messages",
    completion_only=True,
    targets="all-linear",
    max_samples=128,
    model=AutoModelForCausalLM.from_pretrained(model_name),
    tokenizer=AutoTokenizer.from_pretrained(model_name),
    dataset=load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft"),
)
```

The PEFT config corresponding to a prediction uses `r=prediction.recommended_rank`, `lora_alpha=256`, and `target_modules=prediction.target_module_suffixes()`.

## Citation

```
@misc{engram2026loramemorize,
  author = {{Engram}},
  title = {Predicting LoRA size for any dataset},
  year = {2026},
  howpublished = {Engram blog},
  url = {https://engram.com/blog/lora-size}
}
```
