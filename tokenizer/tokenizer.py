class CharTokenizer:

    UNK_TOKEN = "<unk>"

    def __init__(self, text: str):
        # 收集语料中出现过的所有字符
        self.chars = sorted(set(text))

        # 字符 -> ID
        self.stoi = {
            ch: idx
            for idx, ch in enumerate(self.chars)
        }

        self.unk_id=len(self.chars)
        self.stoi[self.UNK_TOKEN] = self.unk_id

        # ID -> 字符
        self.itos = {
            idx: ch
            for idx, ch in enumerate(self.chars)
        }

        self.itos[self.unk_id] = self.UNK_TOKEN

        self.vocab_size = len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[idx] for idx in ids)
