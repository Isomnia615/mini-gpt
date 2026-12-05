from collections import Counter
from pathlib import Path
import heapq


class BPETokenizer:

    UNK_TOKEN = "<unk>"

    # 文本超过这个长度时自动切换到增量式训练（见 _train_fast）
    FAST_THRESHOLD = 200_000

    def __init__(self):
        self.vocab = {}
        self.stoi = {}
        self.merges = []
        self.chars = []
        self.unk_id = None
        # 训练过程记录：[(已合并步数, 当前 token 总数)]
        self.train_history = []

    def init_vocab(self, text:str):
        chars = sorted(set(text))
        self.chars = chars
        self.vocab={
            idx:ch
            for idx, ch in enumerate(chars)
        }
        self.stoi = {
            ch: idx
            for idx, ch in enumerate(chars)
        }
        self.unk_id = len(chars)
        self.vocab[self.unk_id] = self.UNK_TOKEN
        self.stoi[self.UNK_TOKEN] = self.unk_id

        self.merges = []
        self.train_history = []

    @property
    def vocab_size(self):
        return len(self.vocab)

    def get_stats(self,ids:list[int]):
        stats = Counter()
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            stats[pair] += 1
        return stats

    def merge_pair(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                merged_ids.append(new_id)
                i += 2
            else:
                merged_ids.append(ids[i])
                i += 1
        return merged_ids

    def encode(self, text: str):
        if self.unk_id is None:
            raise ValueError("Tokenizer vocabulary has not been initialized")

        # 第一步：将文本转换为初始字符 ID
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]

        # 第二步：按照训练时的顺序应用合并规则
        for left_id, right_id, new_id in self.merges:

            ids = self.merge_pair(
                ids,
                (left_id, right_id),
                new_id
            )

        return ids

    def decode(self, ids: list[int]):
        return "".join(
            self.vocab[token_id]
            for token_id in ids
        )


    def train(self, text: str, num_merges: int = 50, fast: bool | None = None):
        """训练 BPE。

        fast=None 时按文本长度自动选择：长语料走 _train_fast（增量计数 + 链表），
        短文本走 _train_naive（原实现，便于对照）。
        """
        # 1. 初始化词表
        self.init_vocab(text)

        if fast is None:
            fast = len(text) >= self.FAST_THRESHOLD

        if fast:
            return self._train_fast(text, num_merges)
        return self._train_naive(text, num_merges)

    def _train_naive(self, text: str, num_merges: int = 50):
        """原始实现：每一步都对整条序列重新统计、重新合并，仅供小文本对照。"""
        ids = self.encode(text)

        print("初始词表大小：", self.vocab_size)
        print("初始序列长度：", len(ids))

        for step in range(num_merges):
            stats = self.get_stats(ids)

            if not stats:
                print("没有更多可合并的 Token 对")
                break

            pair, frequency = stats.most_common(1)[0]
            new_id = self.vocab_size
            new_token = self.vocab[pair[0]] + self.vocab[pair[1]]

            old_length = len(ids)
            ids = self.merge_pair(ids, pair, new_id)
            assert len(ids) < old_length

            self.vocab[new_id] = new_token
            self.merges.append((pair[0], pair[1], new_id))
            self.train_history.append((step + 1, len(ids)))

            if (step + 1) % 50 == 0:
                print(
                    f"merge {step + 1}/{num_merges}，当前序列长度 {len(ids)}",
                    flush=True,
                )

        print("最终词表大小：", self.vocab_size)
        print("最终序列长度：", len(ids))
        return ids

    def _train_fast(self, text: str, num_merges: int = 50):
        """增量式 BPE 训练。

        与 _train_naive 的合并语义一致（每一步取全局最高频的相邻对，从左到右
        非重叠合并），但不再每步扫描整条序列：

        - 序列用数组 + 双向链表表示，合并只改动局部指针；
        - 相邻对计数在合并时增量更新，配合惰性堆取最大值；
        - 每个 token 维护出现位置集合，合并时只遍历出现较少的一侧。

        这样总工作量与“真正发生的合并次数”成正比，而不是 num_merges × 文本长度。
        """
        import time

        import numpy as np

        n = len(text)
        if n < 2:
            print("文本太短，无法训练")
            return list(self.encode(text))

        # token id 上限：字符表 + unk + 每一步新增一个
        cap = len(self.chars) + 1 + num_merges
        stoi = self.stoi
        tok = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=n)

        nxt = np.arange(1, n + 1, dtype=np.int32)
        nxt[-1] = -1
        prv = np.arange(-1, n - 1, dtype=np.int32)
        if n:
            prv[0] = -1

        # 初始相邻对计数（用 int64 打包 (a, b) 作为键，省掉元组开销）
        codes = tok[:-1] * cap + tok[1:]
        uniq, cnts = np.unique(codes, return_counts=True)
        del codes
        counts: dict[int, int] = {
            int(k): int(c) for k, c in zip(uniq.tolist(), cnts.tolist())
        }
        del uniq, cnts

        # 每个 token 的出现位置
        occ: dict[int, set[int]] = {}
        flat = tok.tolist()
        for i, token in enumerate(flat):
            bucket = occ.get(token)
            if bucket is None:
                occ[token] = bucket = set()
            bucket.add(i)
        del flat

        def bump(key: int, delta: int) -> None:
            c = counts.get(key, 0) + delta
            if c > 0:
                counts[key] = c
                heapq.heappush(heap, (-c, key))
            else:
                counts.pop(key, None)

        heap = [(-c, k) for k, c in counts.items()]
        heapq.heapify(heap)

        print("初始词表大小：", self.vocab_size)
        print("初始序列长度：", n)
        started = time.perf_counter()
        alive = n

        for step in range(num_merges):
            # 取当前最高频的对（跳过过期的堆元素）
            while heap:
                negc, key = heap[0]
                if counts.get(key) == -negc:
                    break
                heapq.heappop(heap)
            if not heap:
                print("没有更多可合并的 Token 对")
                break

            negc, key = heapq.heappop(heap)
            a, b = divmod(key, cap)
            new_id = len(self.vocab)

            occ_a = occ.get(a) or set()
            occ_b = occ.get(b) or set()

            matches: list[tuple[int, int]] = []
            if a == b:
                # 相同 token 相并时要从左到右贪心配对，避免重叠
                last = -1
                for i in sorted(occ_a):
                    if i <= last or tok[i] != a:
                        continue
                    j = int(nxt[i])
                    if j >= 0 and tok[j] == b:
                        matches.append((i, j))
                        last = j
            elif len(occ_a) <= len(occ_b):
                for i in list(occ_a):
                    if tok[i] != a:
                        continue
                    j = int(nxt[i])
                    if j >= 0 and tok[j] == b:
                        matches.append((i, j))
            else:
                for j in list(occ_b):
                    if tok[j] != b:
                        continue
                    i = int(prv[j])
                    if i >= 0 and tok[i] == a:
                        matches.append((i, j))

            if not matches:
                # 计数与序列不一致（理论上不会发生），丢弃后继续
                counts.pop(key, None)
                continue

            bucket_new = occ.get(new_id)
            if bucket_new is None:
                occ[new_id] = bucket_new = set()

            for i, j in matches:
                p = int(prv[i])
                q = int(nxt[j])

                if p >= 0:
                    bump(int(tok[p]) * cap + a, -1)
                if q >= 0:
                    bump(b * cap + int(tok[q]), -1)

                occ[a].discard(i)
                occ[b].discard(j)
                tok[i] = new_id
                bucket_new.add(i)
                tok[j] = -1
                nxt[i] = q
                prv[j] = -1
                nxt[j] = -1
                if q >= 0:
                    prv[q] = i

                if p >= 0:
                    bump(int(tok[p]) * cap + new_id, 1)
                if q >= 0:
                    bump(new_id * cap + int(tok[q]), 1)

            occ.pop(-1, None)

            # 这个对被消耗掉了：计数归零后从字典移除，避免后续被当成有效对
            bump(key, -len(matches))

            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.merges.append((a, b, new_id))
            alive -= len(matches)
            self.train_history.append((step + 1, alive))

            if (step + 1) % 50 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"merge {step + 1}/{num_merges}，当前序列长度 {alive}"
                    f"（{elapsed:.0f}s）",
                    flush=True,
                )

        ids = tok[tok >= 0].tolist()

        print("最终词表大小：", self.vocab_size)
        print("最终序列长度：", len(ids))
        return ids


    def save(self, path="tokenizer.json"):
        import json

        data = {
            # 初始字符列表
            "chars": self.chars,
            "unk_token": self.UNK_TOKEN,
            # 合并规则列表，顺序很重要：encode 时必须按训练时的顺序重放
            "merges": self.merges,
        }

        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path="tokenizer.json"):
        import json

        data = json.loads(Path(path).read_text(encoding="utf-8"))

        tok = cls()
        tok.chars = data["chars"]
        tok.vocab = {idx: ch for idx, ch in enumerate(tok.chars)}
        tok.stoi = {ch: idx for idx, ch in enumerate(tok.chars)}

        tok.unk_id = len(tok.chars)
        tok.vocab[tok.unk_id] = data.get("unk_token", cls.UNK_TOKEN)
        tok.stoi[tok.vocab[tok.unk_id]] = tok.unk_id

        tok.merges = []
        for left_id, right_id, new_id in data["merges"]:
            assert new_id == len(tok.vocab), "merge 规则与词表不一致"
            tok.vocab[new_id] = tok.vocab[left_id] + tok.vocab[right_id]
            tok.merges.append((left_id, right_id, new_id))

        return tok
