# ゼロから作る日本語 LLM（StoryGPT 日本語版）

動画 **"Build an LLM From Scratch in 30 Minutes"** のコード（[skundu42/llm-from-scratch](https://github.com/skundu42/llm-from-scratch)）を日本語向けに改造したものです。
元のコードと動画の著作権は原作者にあります。
約 3,566 万パラメータの小さな GPT 型言語モデルを PyTorch だけで実装し、

1. 日本語の子ども向け物語（TinyStories-JA）で **事前学習** して「日本語の物語を続けて書ける」ベースモデルを作り、
2. 日本語の物語データ（SimpleStories-JA）で **指示チューニング（SFT）** して「話題・テーマなどの指示に沿った物語を書ける」モデルにします。

```
prepare.py ──▶ tokenizer.json / train.bin / validation.bin
                      │
train.py   ──▶ storygpt.pt            （ベースモデル）
                      │
sft.py     ──▶ storygpt-instruct.pt   （指示に従うモデル）＋ 物語を1つ生成
```

---

## ファイル構成

| ファイル | 役割 |
|---|---|
| `prepare.py` | TinyStories-JA をダウンロードし、日本語用 BPE トークナイザを学習して `tokenizer.json` を保存。全話をトークン化して `train.bin` / `validation.bin` に書き出す |
| `model.py` | モデル本体（`GPT`）と文章生成関数 `generate()` |
| `train.py` | 事前学習。20,000 ステップ学習して `storygpt.pt` を保存 |
| `sft.py` | 指示チューニング。2,000 ステップ学習して `storygpt-instruct.pt` を保存し、最後に物語を 1 つ生成して表示 |
| `chat.py` | 学習済みモデルで物語を生成。生成パラメータを実行時に指定でき、結果をパラメータと共にログファイル（JSONL と 1 件ごとのテキスト）へ保存 |
| `test_tokenizer.py` | トークナイザ（特殊トークン・往復変換・NFKC 正規化）とモデル語彙数のテスト |
| `test_sft.py` | SFT 用の指示文（`make_prompt`）のテスト |
| `test_chat.py` | `chat.py` の引数・指示文の組み立て・ログ保存・シードによる再現性のテスト |
| `requirements.txt` | 依存パッケージ（torch, numpy, datasets, tokenizers） |

生成物（`*.bin`, `*.pt`, `tokenizer.json`, `logs/`）は `.gitignore` で除外しています。

---

## 仕組み

### 1. データとトークナイザ（`prepare.py`）

- **データ**: [shibatch/TinyStories-JA](https://huggingface.co/datasets/shibatch/TinyStories-JA)
  （英語の TinyStories 約 212 万話を日本語に翻訳したもの）の `text_ja` 列だけを使います。空の話は除きます。
- **トークナイザ**: Hugging Face `tokenizers` のバイトレベル BPE を自前で学習します。
  - 語彙数 **16,384**（英語版の 8,192 の 2 倍。日本語は文字の種類が多いため）。`uint16` で保存するため上限は 65,536
  - **NFKC 正規化**: 全角英数字・記号（「！」「３」など）を半角に揃えて表記ゆれを減らす
  - **バイトレベル**: どんな文字も UTF-8 のバイト列として扱えるので未知語（UNK）が出ない
  - 特殊トークン: `<|endoftext|>`（話の区切り）、`<|user|>`、`<|assistant|>`（SFT 用）
  - 学習に使うのは先頭 **5 万話** だけです。日本語は空白で区切られないため BPE 学習のメモリ消費が大きく、
    実測で 5 万話 7.3GB、10 万話 13.4GB、50 万話では 32GB 環境でメモリ不足になりました（圧縮率は 5 万話でも 10 万話でもほぼ同じ約 3 文字/トークン）。
- **トークン化**: 全話をトークン化し、各話の末尾に `<|endoftext|>` を付けて 1 本につなげ、`uint16` の生バイナリとして保存します。
  - `train.bin`: 約 3.66 億トークン（約 733MB）
  - `validation.bin`: 約 368 万トークン

### 2. モデル（`model.py`）

現代的な LLM（Llama 系）と同じ部品を使った、デコーダのみの Transformer です。

| 項目 | 値 |
|---|---|
| パラメータ数 | 35,660,288（語彙 16,384 の場合） |
| 層数 | 8 |
| モデル幅 `d_model` | 512 |
| アテンションヘッド | 8（1 ヘッド 64 次元） |
| コンテキスト長 | 512 トークン |
| MLP | SwiGLU（512 → 1536 → 512） |
| 語彙数 | `tokenizer.json` から自動取得 |

データの流れ:

```
トークンID ─▶ 埋め込み(tok_emb) ─▶ [Block × 8] ─▶ RMSNorm ─▶ 出力層(head) ─▶ 次トークンの確率
                                     │
                     x = x + Attention(RMSNorm(x))   … トークン同士で文脈を共有
                     x = x + MLP(RMSNorm(x))         … 各トークンが自分の表現を更新
```

- **RoPE（回転位置埋め込み）**: 位置情報を埋め込みに足すのではなく、Q と K のベクトルを位置に応じた角度で回転させて表現します（`rope_tables` / `rope`）。
- **因果的アテンション**: `F.scaled_dot_product_attention(..., is_causal=True)` で「未来のトークンを見ない」マスク付きアテンションを計算します。
- **RMSNorm**: LayerNorm より軽い正規化。各サブ層の前にかける Pre-Norm 構成です。
- **SwiGLU MLP**: `down(silu(gate(x)) * up(x))`。
- **重み共有（weight tying）**: 入力の埋め込み行列と出力層の重みを共有し、パラメータを節約します。
- **損失**: 次トークン予測のクロスエントロピー。ラベルが `-1` の位置は無視されます（SFT で使用）。
- **生成 `generate()`**: 直近 512 トークンを入力し、最後の位置のロジットを温度 0.8 で割り、上位 50 個（top-k）からサンプリングします。`<|endoftext|>` が出たら終了します。

### 3. 事前学習（`train.py`）

- `train.bin` からランダムな位置の 513 トークンを切り出し、入力 `x` と 1 つずらした正解 `y` を作ります（バッチ 32）。
- 勾配累積 2 回で 1 ステップあたり **32 × 512 × 2 = 32,768 トークン**。20,000 ステップで約 6.55 億トークン（データの約 1.8 周）を学習します。
- 最適化: AdamW（β = 0.9, 0.95、行列のみ weight decay 0.1）、勾配クリップ 1.0。
- 学習率: 最初の 1,000 ステップで 1e-3 まで線形に上げ（ウォームアップ）、その後コサインカーブで 1e-4 まで下げます。
- bfloat16 の autocast で計算します。CUDA かつ `triton` が入っている場合のみ `torch.compile` で高速化します（Windows では通常 triton が無いため、コンパイルせずに学習します）。
- 500 ステップごとに train / validation の損失を表示し、最後に `storygpt.pt` を保存します。

### 4. 指示チューニング（`sft.py`）

- **データ**: [SimpleStories/SimpleStories-JA](https://huggingface.co/datasets/SimpleStories/SimpleStories-JA) の先頭 10 万話。
  各話には「話題・テーマ・文体・特徴・文法・語り手・書き出し」などの付加情報があり、これを指示文に変換します。
- **指示文の作り方（`make_prompt`）**: 付加情報を「項目: 値」の形で 1 行ずつ並べます。
  各項目は 70% の確率で残し（最低 1 つは残す）、一部の条件だけ指定されても書けるようにしています。

  ```
  話題: 森の冒険
  テーマ: 友情
  書き出し: む
  ```

- **学習データの形式**:

  ```
  <|user|> 指示文 <|assistant|> 物語 <|endoftext|>
  ```

  指示文部分のラベルは `-1` にして **損失を計算しません**。モデルは「指示を読んで物語を書く」部分だけを学習します。
  パディングも `-1` なので採点されません。
- `storygpt.pt` を読み込み、学習率 1e-4（事前学習の 1/10）で 2,000 ステップ（バッチ 32）学習し、`storygpt-instruct.pt` を保存します。
- 最後に次の指示で物語を 1 つ生成して表示します。

  ```
  話題: 森の冒険
  テーマ: 友情
  書き出し: む
  ```

---

## 使い方

### 必要な環境

- **NVIDIA GPU（CUDA）** または **Apple Silicon Mac（MPS）**（CPU のみの環境は想定していません）
- Python 3.10 以上
- メモリ 16GB 以上推奨（トークナイザ学習のピークが約 7.3GB）
- ディスク 約 1GB 以上の空き（`train.bin` 約 733MB、モデル各 約 143MB ＋ データセットのキャッシュ）
- 初回はデータセットのダウンロードのためネット接続が必要

### インストール

```bash
pip install -r requirements.txt
```

CUDA 版の PyTorch が必要な場合は、[PyTorch 公式サイト](https://pytorch.org/get-started/locally/) の手順に従って環境に合ったものを入れてください。

### 実行

このフォルダで、次の順に実行します。各スクリプトは前のスクリプトが書き出したファイルを読み込みます。

```bash
python prepare.py   # 1. データ取得 + トークナイザ学習 + トークン化
python train.py     # 2. 事前学習（ベースモデル storygpt.pt）
python sft.py       # 3. 指示チューニング（storygpt-instruct.pt）と物語の生成
```

学習中は次のようなログが出ます。

```
35,660,288 parameters
step 0  train 9.7xx  val 9.7xx
step 500  train ...  val ...
```

### テスト

ネット接続・GPU なしで実行できます（小さなコーパスでトークナイザを学習して確認します）。

```bash
python -m pytest
```

### 学習済みモデルで物語を生成する

`sft.py` は最後に 1 回だけ生成しますが、`chat.py` を使うと学習済みモデルで好きな指示・パラメータで生成できます。
CUDA / MPS が無い環境では CPU で動きます（生成だけなら CPU でも実用的な速さです）。

```bash
# 項目ごとに指示する（instruct モデル: storygpt-instruct.pt）
python chat.py --topic 海 --theme 勇気 --style 心温まる

# 指示文をそのまま渡す（\n で改行）。3 本生成、温度を下げる、シード固定
python chat.py --prompt "話題: 森の冒険\nテーマ: 友情\n書き出し: む" --num 3 --temperature 0.6 --seed 42

# ベースモデル（storygpt.pt）で書き出しの続きを書かせる
python chat.py --base --prompt "むかしむかし、"

# 対話モード（指示を指定しない場合）。複数行で入力し、空行で生成、/q で終了
python chat.py --temperature 0.7
```

出力例:

```
model: storygpt-instruct.pt（instruct）  device: cuda

--- 1/1  (seed 1, 76 tokens, 0.6s) ---
せんきょうが泳ぐ小さな魚がいた。彼はいつも一人で泳いでいた。海は広く、時々怖くなることがある。……

（ログ: logs/chat_log.jsonl に 1 件追記）
（テキストログ: logs/texts/20261220_211353.txt）
```

#### 指定できるパラメータ

| 引数 | 既定値 | 説明 |
|---|---|---|
| `--prompt` | なし | 指示文（instruct）または書き出し（`--base`）。`\n` で改行 |
| `--topic` / `--theme` / `--style` / `--feature` / `--grammar` / `--persona` / `--initial` | なし | 指示の各項目（話題 / テーマ / 文体 / 特徴 / 文法 / 語り手 / 書き出し）。`--prompt` と併用すると後ろに追加 |
| `--base` | オフ | ベースモデルとして使う（指示用の特殊トークンを付けず、続きを書かせる） |
| `--model` | `storygpt-instruct.pt`（`--base` 時は `storygpt.pt`） | 重みファイル |
| `--tokenizer` | `tokenizer.json` | トークナイザ |
| `--device` | 自動（cuda → mps → cpu） | 実行デバイス |
| `--temperature` | 0.8 | 温度。小さくすると無難に、大きくすると多様に（その分崩れやすく）なる |
| `--top_k` | 50 | 上位何トークンの中からサンプリングするか |
| `--max_new` | 400 | 生成する最大トークン数。これに達すると「打ち切り」になる |
| `--num` | 1 | 同じ指示で何本生成するか |
| `--seed` | 現在時刻から決定 | 乱数シード。n 本目は `seed + n - 1` を使う |
| `--log` | `logs/chat_log.jsonl` | ログファイル（追記） |
| `--text_log_dir` | `logs/texts` | 1 件ごとのテキストログの保存先 |
| `--no_text_log` | オフ | テキストログを保存しない（JSONL には保存する） |
| `--no_log` | オフ | ログを保存しない（JSONL・テキストとも） |

一覧は `python chat.py --help` でも確認できます。

#### ログ

生成した 1 本ごとに、パラメータと結果を 1 行の JSON として `--log` のファイルへ追記します（UTF-8、日本語はそのまま）。

```json
{"time": "2026-12-20T21:13:53",
 "params": {"mode": "instruct", "model": "storygpt-instruct.pt", "tokenizer": "tokenizer.json", "device": "cuda",
            "temperature": 0.8, "top_k": 50, "max_new": 200, "seed": 1},
 "prompt": "話題: 海\nテーマ: 勇気", "index": 0,
 "output": "せんきょうが泳ぐ小さな魚がいた。……", "tokens": 76, "finished": true, "seconds": 0.6}
```

- `seed` は 1 本ごとの値なので、同じモデル・デバイス・パラメータで `--seed` に指定すれば同じ物語を再現できます
- `finished` が `false` の場合は `max_new` に達して途中で打ち切られています
- 実際の行は改行なしの 1 行です（上は見やすく折り返しています）。Python なら `[json.loads(l) for l in open(path, encoding="utf-8")]` で読み込めます

あわせて、1 本ごとに `--text_log_dir`（既定 `logs/texts`）へ「年月日_時分秒.txt」（例: `20261220_211353.txt`）というテキストファイルも保存します。同じ秒に複数本生成した場合（`--num` など）は `20261220_211353_1.txt`, `_2` … と番号を付け、既存のファイルは上書きしません。

```
日時: 2026-12-20T21:13:53
mode: instruct
model: storygpt-instruct.pt
tokenizer: tokenizer.json
device: cuda
temperature: 0.8
top_k: 50
max_new: 200
seed: 1
index: 0
tokens: 76
finished: True
seconds: 0.6

=== プロンプト ===
話題: 海
テーマ: 勇気

=== 出力 ===
せんきょうが泳ぐ小さな魚がいた。……
```

### 設定を変えるには

| 変えたいもの | 場所 |
|---|---|
| 語彙数 | `prepare.py` の `VOCAB_SIZE`（モデル側は `tokenizer.json` から自動で追従） |
| トークナイザ学習に使う話数 | `prepare.py` の `TOKENIZER_STORIES`（増やすとメモリ消費が大きく増えます） |
| モデルの大きさ | `model.py` の `Config`（`n_layer`, `n_head`, `d_model`, `block_size`） |
| 事前学習のステップ数・学習率 | `train.py` の `max_steps`, `warmup`, `max_lr`, `min_lr` |
| GPU メモリが足りない場合 | `train.py` の `B` を減らし、その分 `accum` を増やす（1 ステップのトークン数を保てる） |
| SFT のデータ量・ステップ数 | `sft.py` の `split="train[:100000]"` と `range(2_000)` |

※ `prepare.py` の語彙数を変えた場合は、`train.py` から作り直してください（古い `storygpt.pt` とは形が合いません）。

---

## 注意点

- このモデルは学習用の小さなモデルです。子ども向けの短い物語は書けますが、話のつじつまが合わないことや、指示を無視することもあります。一般的な質問応答はできません。
- 学習時間は GPU によって大きく変わります。事前学習が最も時間のかかる工程です。

## 参考

- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)（Eldan & Li, 2023）
- [shibatch/TinyStories-JA](https://huggingface.co/datasets/shibatch/TinyStories-JA)（CDLA-Sharing-1.0）
- [SimpleStories/SimpleStories-JA](https://huggingface.co/datasets/SimpleStories/SimpleStories-JA)（MIT）
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)（一般的な Web テキストでの事前学習用）
- [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)（チャット形式の微調整用）
