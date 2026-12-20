# Build an LLM From Scratch (Japanese version)

> This is a fork of [skundu42/llm-from-scratch](https://github.com/skundu42/llm-from-scratch), adapted to Japanese: pretraining on TinyStories-JA and instruction tuning on SimpleStories-JA. All credit for the original code and video goes to the original author. Japanese documentation: [readme_ja.md](readme_ja.md)

The complete code from the video **"Build an LLM From Scratch in 30 Minutes"**: a small GPT-style language model, built in four files and 236 lines of PyTorch. It is trained on children's stories, then fine-tuned to follow instructions.

| File | What it does |
|---|---|
| `prepare.py` | Downloads [TinyStories-JA](https://huggingface.co/datasets/shibatch/TinyStories-JA) (Japanese translation of TinyStories), trains a 16,384-token byte-level BPE tokenizer (NFKC) and writes the tokens to `train.bin` / `validation.bin` |
| `model.py` | The model: token embeddings, 8 transformer blocks (RoPE attention, RMSNorm, SwiGLU MLP), tied output head, plus `generate()` |
| `test_tokenizer.py` / `test_sft.py` / `test_chat.py` | Tests for the Japanese tokenizer, model vocab size, SFT prompts and `chat.py` (`python -m pytest`) |
| `train.py` | Pretraining: 20,000 steps x 32,768 tokens, AdamW, warmup + cosine learning rate, saves `storygpt.pt` |
| `sft.py` | Instruction tuning on [SimpleStories-JA](https://huggingface.co/datasets/SimpleStories/SimpleStories-JA) (prompts built from its topic/theme/style/feature/first-letter metadata), saves `storygpt-instruct.pt`, then asks it for a story |
| `chat.py` | Generates stories from the trained model with command-line options (prompt fields, temperature, top-k, length, count, seed) and appends each result with its parameters to `logs/chat_log.jsonl`, and also saves each result as its own text file `logs/texts/YYYYMMDD_HHMMSS.txt` (see `readme_ja.md`) |

## The model

| | |
|---|---|
| Parameters | 35,660,288 (with a 16,384 vocab) |
| Layers | 8 |
| Model width | 512 |
| Attention heads | 8 (64 dims each) |
| Context length | 512 tokens |
| MLP | SwiGLU, 512 -> 1536 -> 512 |
| Vocabulary | 16,384 (byte-level BPE, NFKC; read from `tokenizer.json`) |
| Pretraining tokens | 20,000 steps x 32,768 = ~655M (~1.8 epochs of 366M Japanese tokens) |

## Run it

You need an NVIDIA GPU (CUDA) or an Apple Silicon Mac (MPS), and Python 3.10+.

```bash
pip install -r requirements.txt

python prepare.py   # 1. data + tokenizer
python train.py     # 2. pretrain the base model
python sft.py       # 3. instruction-tune it and generate a story
```

Run the scripts in order from this folder. Each one reads the files the previous one wrote.

## Going further

The papers and datasets mentioned in the video:

- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) for pretraining on general web text
- [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) for chat-style fine-tuning
