"""sft.py: teach the story model to follow Japanese instructions (SimpleStories-JA), then chat."""
import random

import torch
from datasets import load_dataset
from tokenizers import Tokenizer

from model import GPT, Config, generate

# SimpleStories-JA の付加情報 → 指示文の項目名（TinyStoriesInstruct の Features/Words の代わり）
FIELDS = [
    ("topic", "話題"),
    ("theme", "テーマ"),
    ("style", "文体"),
    ("feature", "特徴"),
    ("grammar", "文法"),
    ("persona", "語り手"),
    ("initial_letter", "書き出し"),
]


def make_prompt(row, rng, keep=0.7):
    """付加情報から「項目: 値」を1行ずつ並べた指示文を作る。

    TinyStoriesInstruct と同様に、項目をランダムに間引いて（最低1つは残す）
    一部の条件だけを指定されても書けるようにする。
    """
    items = [(name, str(row[key]).strip()) for key, name in FIELDS if str(row.get(key) or "").strip()]
    kept = [it for it in items if rng.random() < keep] or [rng.choice(items)]
    return "\n".join(f"{name}: {value}" for name, value in kept)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "mps"
    tok = Tokenizer.from_file("tokenizer.json")
    U, A, EOT = [tok.token_to_id(s) for s in ["<|user|>", "<|assistant|>", "<|endoftext|>"]]

    # SimpleStories-JA: gpt-4o-mini が日本語で直接生成した約211万話（MIT）。先頭10万話を使う
    rows = load_dataset("SimpleStories/SimpleStories-JA", split="train[:100000]")
    rng = random.Random(0)
    pairs = [(make_prompt(r, rng), r["story"]) for r in rows if r["story"].strip()]

    def example(prompt, story):
        p = [U] + tok.encode(prompt.strip()).ids + [A]
        r = tok.encode(story.strip()).ids + [EOT]
        ids, labels = p + r, [-1] * len(p) + r  # no loss on the prompt
        return ids[:-1], labels[1:]  # shift by one, as in pretraining

    examples = [example(p, s) for p, s in pairs]

    def batch(exs, T=512):
        T = min(T, max(len(x) for x, _ in exs))
        X = torch.full((len(exs), T), EOT)
        Y = torch.full((len(exs), T), -1)  # padding is never graded
        for i, (x, y) in enumerate(exs):
            x, y = x[:T], y[:T]
            X[i, : len(x)] = torch.tensor(x)
            Y[i, : len(y)] = torch.tensor(y)
        return X.to(device), Y.to(device)

    model = GPT(Config(vocab_size=tok.get_vocab_size())).to(device)  # 語彙数はトークナイザに合わせる
    model.load_state_dict(torch.load("storygpt.pt", map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)  # 10x lower
    random.seed(0)
    for step in range(2_000):
        x, y = batch(random.sample(examples, 32))
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 200 == 0:
            print(f"step {step}  loss {loss.item():.3f}")
    torch.save(model.state_dict(), "storygpt-instruct.pt")

    # Talk to it
    model.eval()
    prompt = "話題: 森の冒険\nテーマ: 友情\n書き出し: む"
    ids = [U] + tok.encode(prompt).ids + [A]
    out = generate(model, torch.tensor([ids], device=device), 400, eot=EOT)
    print(tok.decode(out[0, len(ids) :].tolist()))
