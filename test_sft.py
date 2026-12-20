"""test_sft.py: SFT 用の指示文（make_prompt）のテスト。実行: python -m pytest test_sft.py"""
import random

from sft import FIELDS, make_prompt

ROW = {
    "story": "むかし、森に小さなきつねがいました。",
    "topic": "森の冒険",
    "theme": "友情",
    "style": "心温まる",
    "feature": "道徳的教訓",
    "grammar": "",  # 空の項目は指示文に出さない
    "persona": " お坊さん",  # 前後の空白は取り除く
    "initial_letter": "む",
}


def parse(prompt):
    return dict(line.split(": ", 1) for line in prompt.split("\n"))


def test_keep_all_fields():
    p = make_prompt(ROW, random.Random(0), keep=1.0)
    assert p == "話題: 森の冒険\nテーマ: 友情\n文体: 心温まる\n特徴: 道徳的教訓\n語り手: お坊さん\n書き出し: む"


def test_at_least_one_field_and_values_match():
    names = {name: key for key, name in FIELDS}
    rng = random.Random(1)
    for _ in range(200):
        d = parse(make_prompt(ROW, rng, keep=0.3))
        assert len(d) >= 1
        assert "文法" not in d
        for name, value in d.items():
            assert value == ROW[names[name]].strip()


def test_fields_are_dropped_randomly():
    rng = random.Random(2)
    sizes = {len(parse(make_prompt(ROW, rng))) for _ in range(200)}
    assert len(sizes) > 2  # 項目数がばらつく（毎回同じ指示文にならない）
