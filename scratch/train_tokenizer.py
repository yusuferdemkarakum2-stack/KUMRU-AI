"""Train a byte-level BPE tokenizer from the prepared training split."""
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "scratch" / "data" / "train.txt"
OUT = ROOT / "scratch" / "output"
TOKENIZER_PATH = OUT / "tokenizer.json"


def main():
    if not DATA.exists():
        raise FileNotFoundError(
            "Eğitim verisi bulunamadı. Önce: python scratch/prepare_data.py"
        )

    text = DATA.read_text(encoding="utf-8").strip()
    if len(text) < 100:
        raise RuntimeError(
            "Tokenizer eğitimi için veri çok az. "
            "Lisansı uygun Türkçe örnekleri artırın."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    tokenizer.save(str(TOKENIZER_PATH))

    encoded = tokenizer.encode(text).ids
    print(f"BPE tokenizer hazır: {TOKENIZER_PATH}")
    print(f"Sözlük boyutu: {tokenizer.get_vocab_size()}")
    print(f"Eğitim token sayısı: {len(encoded)}")
    print("Not: Küçük veri nedeniyle bu tokenizer da yalnızca prototiptir.")


if __name__ == "__main__":
    main()
