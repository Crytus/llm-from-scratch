"""prepare.py: download TinyStories-JA, train a Japanese BPE tokenizer, write token files."""
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

VOCAB_SIZE = 16384  # 日本語は文字種が多いので英語版(8,192)の2倍。uint16 に収まる上限は 65,536
SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>"]
# トークナイザ学習に使う話数。日本語は空白で区切られず事前分割の単位が長いため BPE 学習のメモリが大きい
# 実測（ピークメモリ / 文字/トークン）: 5万話 7.3GB / 2.99、10万話 13.4GB / 2.99、50万話は 32GB 環境でメモリ不足
TOKENIZER_STORIES = 50_000


def build_tokenizer(vocab_size=VOCAB_SIZE):
    """日本語向けのバイトレベル BPE トークナイザと、その学習器を作る。

    - NFKC 正規化で全角英数字・記号（「！」「３」など）を半角に揃え、表記ゆれを減らす
    - バイトレベルなので未知語（UNK）が出ず、decode(encode(x)) で必ず元の文（正規化後）に戻る
    - GPT-2 系の正規表現による事前分割は空白がなくても「、」「。」などで区切られるため日本語でも使える
    """
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,  # 256 bytes + 3 special tokens + merges
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    return tok, trainer


if __name__ == "__main__":
    # shibatch/TinyStories-JA: roneneldan/TinyStories を日本語に翻訳したもの（約212万話, CDLA-Sharing-1.0）
    # 列は text_en（英語原文）/ text_ja（日本語訳）/ text_hash。ここでは日本語だけを使う
    ds = load_dataset("shibatch/TinyStories-JA")
    ds = ds.map(lambda b: {"text": [t.strip() for t in b["text_ja"]]}, batched=True,
                remove_columns=ds["train"].column_names)
    ds = ds.filter(lambda b: [len(t) > 0 for t in b["text"]], batched=True)  # 空の話を除く

    # 1. 日本語用 BPE トークナイザを学習
    tok, trainer = build_tokenizer()

    def text_batches(split, limit, n=1000):
        for i in range(0, min(limit, len(ds[split])), n):
            yield ds[split][i : min(i + n, limit)]["text"]

    tok.train_from_iterator(text_batches("train", TOKENIZER_STORIES), trainer=trainer)
    tok.save("tokenizer.json")
    assert tok.get_vocab_size() <= 65536  # uint16 で保存するための条件
    EOT = tok.token_to_id("<|endoftext|>")

    # 2. 各話をトークン化し、末尾に <|endoftext|> を付けて uint16 で保存
    def encode(batch):
        enc = tok.encode_batch(batch["text"])
        return {"ids": [e.ids + [EOT] for e in enc]}

    for split in ["train", "validation"]:
        rows = ds[split].map(encode, batched=True, remove_columns=["text"])
        ids = np.fromiter((t for r in rows["ids"] for t in r), dtype=np.uint16)
        ids.tofile(f"{split}.bin")
        print(f"{split}: {len(ids):,} tokens")
