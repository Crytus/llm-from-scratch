"""test_tokenizer.py: 日本語トークナイザとモデル語彙数の整合性テスト（ネット接続・GPU 不要）。

実行: python -m pytest test_tokenizer.py   または   python test_tokenizer.py
"""
import torch
from tokenizers import Tokenizer

from model import GPT, Config
from prepare import SPECIAL_TOKENS, build_tokenizer

# 学習用の小さな日本語コーパス（テスト用）
CORPUS = [
    "むかしむかし、小さな村にリリーという女の子がいました。",
    "リリーは赤いボールで遊ぶのが大好きでした。",
    "ある日、ママが「おやつだよ！」と言いました。",
    "トムとリリーは公園へ行き、大きな木の下でお昼ごはんを食べました。",
    "犬のマックスはしっぽをふって、うれしそうにほえました。",
    "二人はずっと仲良しの友だちになりました。おしまい。",
] * 50


def trained_tokenizer(vocab_size=600):
    tok, trainer = build_tokenizer(vocab_size)
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def test_special_tokens_are_single_ids():
    tok = trained_tokenizer()
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(s) == i
        assert tok.encode(s).ids == [i]  # 特殊トークンは分割されず1トークン


def test_roundtrip_japanese_without_unk():
    # 学習データにない文字（人名用の異体字、絵文字、英数字混じり）でも元に戻ること
    tok = trained_tokenizer()
    texts = CORPUS[:6] + ["𠮷野さんは🐉を見て「すごい!」と叫んだ。", "Tom は 3 個のりんごを食べた。\n改行も保つ。"]
    for t in texts:
        assert tok.decode(tok.encode(t).ids) == tok.normalizer.normalize_str(t)


def test_nfkc_normalization():
    tok = trained_tokenizer()
    # 全角英数字・記号は半角に揃う。ひらがな・カタカナ・漢字は変わらない
    assert tok.decode(tok.encode("ＡＢＣ１２３！？").ids) == "ABC123!?"
    assert tok.decode(tok.encode("ひらがなカタカナ漢字").ids) == "ひらがなカタカナ漢字"


def test_merges_compress_japanese():
    # BPE の結合が効いて、1トークンあたり1文字以上になっていること（UTF-8 では1文字3バイト）
    tok = trained_tokenizer()
    text = "".join(CORPUS[:6])
    assert len(text) / len(tok.encode(text).ids) > 1.0


def test_model_vocab_follows_tokenizer(tmp_path):
    tok = trained_tokenizer()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    loaded = Tokenizer.from_file(str(path))
    cfg = Config(vocab_size=loaded.get_vocab_size(), block_size=64, n_layer=1, n_head=2, d_model=32)
    model = GPT(cfg)
    ids = torch.tensor([loaded.encode(CORPUS[0]).ids[:16]])
    logits = model(ids)
    assert logits.shape == (1, ids.shape[1], loaded.get_vocab_size())
    loss = model(ids[:, :-1], ids[:, 1:])
    assert torch.isfinite(loss)


if __name__ == "__main__":
    import pathlib
    import tempfile

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames[: fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    fn(pathlib.Path(d))
            else:
                fn()
            print("ok", name)
