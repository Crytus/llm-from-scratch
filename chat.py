"""chat.py: 学習済みモデルで日本語の物語を生成し、パラメータと結果をログに保存する。

例:
    python chat.py --topic 海 --theme 勇気 --style 心温まる
    python chat.py --prompt "話題: 森の冒険\nテーマ: 友情" --num 3 --temperature 0.7
    python chat.py --base --prompt "むかしむかし、"     # ベースモデルで続きを書かせる
    python chat.py                                      # 対話モード（空行で生成、/q で終了）
"""
import argparse
import datetime
import json
import os
import sys
import time

import torch
from tokenizers import Tokenizer

from model import GPT, Config, generate
from sft import FIELDS

# 指示文の項目（sft.py と同じ）: 引数名 → 項目名
FIELD_ARGS = {
    "topic": "話題",
    "theme": "テーマ",
    "style": "文体",
    "feature": "特徴",
    "grammar": "文法",
    "persona": "語り手",
    "initial": "書き出し",  # sft.py では initial_letter
}
assert list(FIELD_ARGS.values()) == [name for _, name in FIELDS]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="学習済み StoryGPT で日本語の物語を生成する")
    g = p.add_argument_group("指示（instruct モデル用。--prompt と併用すると --prompt の後ろに追加）")
    g.add_argument("--prompt", help="指示文またはベースモデルの書き出し。\\n で改行できる")
    for key, name in FIELD_ARGS.items():
        g.add_argument(f"--{key}", help=f"{name}")

    m = p.add_argument_group("モデル")
    m.add_argument("--base", action="store_true",
                   help="ベースモデルとして使う（<|user|>/<|assistant|> を付けず、書き出しの続きを書く）")
    m.add_argument("--model", help="重みファイル（既定: instruct なら storygpt-instruct.pt、--base なら storygpt.pt）")
    m.add_argument("--tokenizer", default="tokenizer.json", help="トークナイザ（既定: tokenizer.json）")
    m.add_argument("--device", help="cuda / mps / cpu（既定: 使えるものを自動選択）")

    s = p.add_argument_group("生成")
    s.add_argument("--temperature", type=float, default=0.8, help="温度。小さいほど無難（既定: 0.8）")
    s.add_argument("--top_k", type=int, default=50, help="上位何トークンからサンプリングするか（既定: 50）")
    s.add_argument("--max_new", type=int, default=400, help="生成する最大トークン数（既定: 400）")
    s.add_argument("--num", type=int, default=1, help="同じ指示で生成する本数（既定: 1）")
    s.add_argument("--seed", type=int, help="乱数シード（指定すると結果を再現できる）")

    p.add_argument("--log", default=os.path.join("logs", "chat_log.jsonl"),
                   help="ログファイル（JSONL で追記。既定: logs/chat_log.jsonl）")
    p.add_argument("--text_log_dir", default=os.path.join("logs", "texts"),
                   help="1 件ごとのテキストログ（年月日時分秒.txt）の保存先（既定: logs/texts）")
    p.add_argument("--no_text_log", action="store_true", help="1 件ごとのテキストログを保存しない")
    p.add_argument("--no_log", action="store_true", help="ログを保存しない（JSONL・テキストとも）")

    args = p.parse_args(argv)
    if args.temperature <= 0:
        p.error("--temperature は 0 より大きくしてください")
    if args.top_k < 1:
        p.error("--top_k は 1 以上にしてください")
    if args.max_new < 1 or args.num < 1:
        p.error("--max_new と --num は 1 以上にしてください")
    if args.model is None:
        args.model = "storygpt.pt" if args.base else "storygpt-instruct.pt"
    if args.device is None:
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    return args


def build_prompt(args):
    """--prompt と各項目の引数から指示文を作る。何も指定されていなければ None。"""
    lines = []
    if args.prompt:
        lines += [l.strip() for l in args.prompt.replace("\\n", "\n").split("\n") if l.strip()]
    for key, name in FIELD_ARGS.items():
        value = getattr(args, key)
        if value and value.strip():
            lines.append(f"{name}: {value.strip()}")
    return "\n".join(lines) or None


def load_model(path, tok, device):
    model = GPT(Config(vocab_size=tok.get_vocab_size())).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def encode_prompt(tok, prompt, base):
    """モデルに入れるトークン列を作る。instruct は sft.py の学習形式に合わせる。"""
    if base:
        ids = tok.encode(prompt).ids
        return ids or [tok.token_to_id("<|endoftext|>")]  # 空なら話の区切りから書き始める
    U, A = tok.token_to_id("<|user|>"), tok.token_to_id("<|assistant|>")
    return [U] + tok.encode(prompt).ids + [A]


def generate_story(model, tok, prompt, args):
    """物語を 1 本生成し、(本文, 生成トークン数, 終端まで書けたか) を返す。"""
    eot = tok.token_to_id("<|endoftext|>")
    ids = encode_prompt(tok, prompt, args.base)
    top_k = min(args.top_k, tok.get_vocab_size())
    out = generate(model, torch.tensor([ids], device=args.device), args.max_new, eot=eot,
                   temperature=args.temperature, top_k=top_k)
    new = out[0, len(ids):].tolist()
    finished = len(new) > 0 and new[-1] == eot
    if finished:
        new = new[:-1]
    text = tok.decode(new)
    if args.base:
        text = tok.decode(tok.encode(prompt).ids) + text  # 書き出しも含めて表示する
    return text, len(new), finished


def log_record(args, prompt, index, seed, text, n_tokens, finished, seconds):
    """ログ 1 件分（パラメータ + 結果）。"""
    return {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "params": {
            "mode": "base" if args.base else "instruct",
            "model": args.model,
            "tokenizer": args.tokenizer,
            "device": args.device,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "max_new": args.max_new,
            "seed": seed,
        },
        "prompt": prompt,
        "index": index,
        "output": text,
        "tokens": n_tokens,
        "finished": finished,  # False なら max_new で打ち切られた
        "seconds": round(seconds, 2),
    }


def write_log(path, records):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def format_text_log(r):
    """ログ 1 件分を人が読みやすいテキストにする。"""
    p = r["params"]
    lines = [f"日時: {r['time']}"]
    lines += [f"{k}: {v}" for k, v in p.items()]
    lines += [
        f"index: {r['index']}",
        f"tokens: {r['tokens']}",
        f"finished: {r['finished']}" + ("" if r["finished"] else "（max_new で打ち切り）"),
        f"seconds: {r['seconds']}",
        "",
        "=== プロンプト ===",
        r["prompt"],
        "",
        "=== 出力 ===",
        r["output"],
        "",
    ]
    return "\n".join(lines)


def write_text_logs(directory, records):
    """1 件ごとに「年月日時分秒.txt」として保存し、書いたパスのリストを返す。
    同じ秒に複数件ある場合は _1, _2 … を付けて上書きを防ぐ。"""
    os.makedirs(directory, exist_ok=True)
    paths = []
    for r in records:
        stamp = datetime.datetime.fromisoformat(r["time"]).strftime("%Y%m%d_%H%M%S")
        path, n = os.path.join(directory, f"{stamp}.txt"), 0
        while True:
            try:
                # "x" モード: 既に存在すれば失敗するので、番号を変えて再試行する
                with open(path, "x", encoding="utf-8", newline="\n") as f:
                    f.write(format_text_log(r))
                break
            except FileExistsError:
                n += 1
                path = os.path.join(directory, f"{stamp}_{n}.txt")
        paths.append(path)
    return paths


def run(model, tok, prompt, args, base_seed):
    """指定本数を生成して表示し、ログ用レコードを返す。"""
    records = []
    for i in range(args.num):
        seed = base_seed + i  # 1 本ごとにシードを記録し、個別に再現できるようにする
        torch.manual_seed(seed)
        t0 = time.time()
        text, n, finished = generate_story(model, tok, prompt, args)
        dt = time.time() - t0
        print(f"\n--- {i + 1}/{args.num}  (seed {seed}, {n} tokens, {dt:.1f}s"
              f"{'' if finished else ', 打ち切り'}) ---")
        print(text)
        records.append(log_record(args, prompt, i, seed, text, n, finished, dt))
    return records


def read_prompt_interactive(base):
    """対話モードで指示を読む。空行で確定、/q か EOF で None。"""
    hint = "書き出し" if base else "指示（例: 話題: 海 / テーマ: 勇気）"
    print(f"\n{hint}を入力（複数行可、空行で生成、/q で終了）:")
    lines = []
    while True:
        try:
            line = input("> " if not lines else ". ")
        except EOFError:
            return None
        if line.strip() == "/q":
            return None
        if not line.strip():
            if lines or base:
                return "\n".join(lines)
            continue
        lines.append(line.strip())


def main(argv=None):
    # Windows でも日本語を正しく入出力する（パイプ入力は既定だと cp932 で読まれて化ける）
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    for path in (args.tokenizer, args.model):
        if not os.path.exists(path):
            sys.exit(f"{path} が見つかりません。先に prepare.py / train.py / sft.py を実行してください。")
    tok = Tokenizer.from_file(args.tokenizer)
    model = load_model(args.model, tok, args.device)
    print(f"model: {args.model}（{'base' if args.base else 'instruct'}）  device: {args.device}")

    base_seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000
    prompt = build_prompt(args)
    interactive = prompt is None and not (args.base and args.prompt is not None)

    while True:
        if interactive:
            prompt = read_prompt_interactive(args.base)
            if prompt is None:
                break
        records = run(model, tok, prompt or "", args, base_seed)
        base_seed += args.num
        if not args.no_log:
            write_log(args.log, records)
            print(f"\n（ログ: {args.log} に {len(records)} 件追記）")
            if not args.no_text_log:
                paths = write_text_logs(args.text_log_dir, records)
                print(f"（テキストログ: {', '.join(paths)}）")
        if not interactive:
            break


if __name__ == "__main__":
    main()
