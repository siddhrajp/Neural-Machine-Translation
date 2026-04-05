# Neural Machine Translation with Transformers

> German → English translation built from scratch using PyTorch Seq2Seq Transformer.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?style=flat-square&logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-datasets-FFD21E?style=flat-square&logo=huggingface)
![Gradio](https://img.shields.io/badge/Gradio-demo-FF7C00?style=flat-square)
![BLEU](https://img.shields.io/badge/Corpus%20BLEU-35.19-brightgreen?style=flat-square)

---

## What It Does

A full Seq2Seq Transformer trained from scratch on the Multi30k benchmark (29k German–English sentence pairs). Given a German sentence, the model generates an English translation using either greedy or beam search decoding.

```
Input  (DE): ein hell gekleideter mann fotografiert eine gruppe von männern
Output (EN): a light clothed man photographs a group of men
```

---

## Results

Evaluated with **corpus BLEU** on the full 1,000-sentence Multi30k test set:

| Decoding Method | Corpus BLEU |
|---|---|
| Greedy | 34.03 |
| Beam Search (k=5) | **35.19** |
| Improvement | +1.17 |

Beam search uses **length-normalized scoring** to avoid systematic preference for shorter translations.

---

## Architecture

```
German Input
     │
     ▼
[Token Embedding + Positional Encoding]
     │
     ▼
[Transformer Encoder — 3 layers, 8 heads]
     │ memory
     ▼
[Transformer Decoder — 3 layers, 8 heads]  ← cross-attends to encoder memory
     │
     ▼
[Linear → Softmax → English token]
```

---

## Tech Stack

| Component | Details |
|---|---|
| Model | PyTorch `nn.Transformer` (Vaswani et al., 2017) |
| Dataset | Multi30k DE→EN via HuggingFace `datasets` |
| Tokenizer | Whitespace (pre-tokenized dataset) |
| Vocabulary | Custom Counter-based, min_freq=2 |
| Training | 15 epochs, Adam, LR=1e-4, gradient clip=1.0 |
| Decoding | Greedy + Beam Search (k=5) with length normalization |
| Evaluation | NLTK corpus_bleu on 1,000 test sentences |
| Visualization | Encoder self-attention heatmaps (all 8 heads) |
| Demo | Gradio interface with greedy/beam toggle |
| Hardware | Google Colab Pro — NVIDIA A100 GPU |

---

## Attention Visualization

Encoder self-attention weights extracted per head using `need_weights=True, average_attn_weights=False`. Different heads specialize in different linguistic patterns — local adjacency, verb-object dependencies, broader sentential context.

![Attention All Heads](attention_all_heads.png)

![Attention Head 0](attention_heatmap.png)

---

## Hyperparameters

| Parameter | Value |
|---|---|
| d_model | 512 |
| Attention heads | 8 |
| Encoder/Decoder layers | 3 + 3 |
| FFN hidden dim | 512 |
| Dropout | 0.1 |
| Batch size | 128 |
| Epochs | 15 |
| Weight init | Xavier uniform |

---

## References

- Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS 2017.
- Elliott et al. (2016). *Multi30K: Multilingual English-German Image Descriptions.*
- Papineni et al. (2002). *BLEU: A Method for Automatic Evaluation of Machine Translation.*

---

*Siddhraj Parmar — Boston University, CS664 Artificial Intelligence*
