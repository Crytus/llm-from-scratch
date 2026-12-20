"""test_chat.py: chat.py のテスト（小さなモデルを CPU で使うので GPU・学習済み重み不要）。

実行: python -m pytest test_chat.py
"""
import json
import os

import pytest
import torch

import chat
from model import GPT, Config
from test_tokenizer import trained_tokenizer


def args_of(*argv):
    return chat.parse_args(["--device", "cpu", *argv])


def test_defaults():
    a = args_of()
    assert (a.temperature, a.top_k, a.max_new, a.num) == (0.8, 50, 400, 1)
    assert a.model == "storygpt-instruct.pt"
    assert args_of("--base").model == "storygpt.pt"


@pytest.mark.parametrize("bad", [["--temperature", "0"], ["--top_k", "0"], ["--num", "0"]])
def test_invalid_params_rejected(bad):
    with pytest.raises(SystemExit):
        args_of(*bad)


def test_build_prompt_from_fields_and_prompt():
    a = args_of("--prompt", "話題: 海\\nテーマ: 勇気", "--style", " 心温まる ", "--initial", "む")
    assert chat.build_prompt(a) == "話題: 海\nテーマ: 勇気\n文体: 心温まる\n書き出し: む"
    assert chat.build_prompt(args_of()) is None


def test_encode_prompt_formats():
    tok = trained_tokenizer()
    U, A, EOT = [tok.token_to_id(s) for s in ["<|user|>", "<|assistant|>", "<|endoftext|>"]]
    ids = chat.encode_prompt(tok, "話題: 森", base=False)
    assert ids[0] == U and ids[-1] == A
    assert chat.encode_prompt(tok, "", base=True) == [EOT]


def test_run_writes_log_with_params(tmp_path):
    tok = trained_tokenizer()
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=tok.get_vocab_size(), n_layer=1, n_head=2, d_model=32, block_size=64)).eval()
    a = args_of("--topic", "海", "--num", "2", "--max_new", "10", "--top_k", "100000", "--seed", "7")
    prompt = chat.build_prompt(a)

    recs = chat.run(model, tok, prompt, a, base_seed=7)
    log = tmp_path / "sub" / "log.jsonl"
    chat.write_log(str(log), recs)
    chat.write_log(str(log), recs[:1])  # 追記されること

    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    r = lines[0]
    assert r["prompt"] == "話題: 海"
    assert r["params"]["temperature"] == 0.8 and r["params"]["top_k"] == 100000
    assert r["params"]["mode"] == "instruct" and r["params"]["max_new"] == 10
    assert [l["params"]["seed"] for l in lines[:2]] == [7, 8]
    assert 0 < r["tokens"] <= 10 and isinstance(r["output"], str)

    # 同じシードなら同じ結果になる（再現性）
    again = chat.run(model, tok, prompt, a, base_seed=7)
    assert [x["output"] for x in again] == [x["output"] for x in recs]


def test_write_text_logs_one_file_per_record(tmp_path):
    rec = {
        "time": "2026-12-20T21:13:53",
        "params": {"mode": "instruct", "temperature": 0.8, "top_k": 50, "max_new": 10, "seed": 7},
        "prompt": "話題: 海", "index": 0, "output": "むかしむかし。",
        "tokens": 5, "finished": False, "seconds": 0.12,
    }
    d = tmp_path / "texts"
    paths = chat.write_text_logs(str(d), [rec, dict(rec, index=1)])
    paths += chat.write_text_logs(str(d), [rec])  # 再実行でも上書きしない

    names = [os.path.basename(p) for p in paths]
    assert names == ["20261220_211353.txt", "20261220_211353_1.txt", "20261220_211353_2.txt"]
    text = (d / "20261220_211353.txt").read_text(encoding="utf-8")
    assert "日時: 2026-12-20T21:13:53" in text and "seed: 7" in text
    assert "話題: 海" in text and "むかしむかし。" in text and "打ち切り" in text
    assert "index: 1" in (d / "20261220_211353_1.txt").read_text(encoding="utf-8")


def test_text_log_args():
    a = args_of()
    assert a.text_log_dir.replace("\\", "/") == "logs/texts" and not a.no_text_log
    assert args_of("--no_text_log", "--text_log_dir", "out").text_log_dir == "out"
