# mini-gpt

从零实现的字符级中文古典文学语言模型：decoder-only Transformer（RoPE 位置编码、pre-LN、权重共享），
在自建的 1940 万字语料上训练，附带完整的训练/生成工具、两组性能实验与开销分析。

## 亮点

- **纯手写实现**：多注意力、RoPE、FFN、残差与 LayerNorm、KV Cache 全部从零写，不依赖 `transformers`。
- **自建语料 1940 万字**：四大名著 + 三言二拍 + 封神演义 + 聊斋 + 资治通鉴 + 经史子集 + 全唐诗/全宋词/元曲，
覆盖白话小说、文言小说、史书、经部、诸子、散文、诗词曲、蒙学等体裁。
- **BPE 加速训练**：`tokenizer/bpe.py` 用「数组 + 双向链表 + 增量计数 + 惰性堆」，把 1940 万字、1200 merges 的
  训练从「数小时」压到 **约 40 秒**。
- **两组可复现的性能实验**：batch size × sequence length 网格扫描、KV Cache 加速比与显存，均落盘为 jsonl。

## 目录结构

```
models/     GPT 各组件（attention / RoPE / FFN / block / forward）与训练循环、checkpoint
tokenizer/  BPE 分词器（含快速训练实现）
data/       语料、数据准备、Dataset、语料说明 CORPUS.md
train/      训练入口、学习率调度、文本生成
bench/      性能实验：train_bs_seq.py（bs×seq）、kv_cache.py（KV 缓存）
test/       单 batch 过拟合冒烟测试
```

## 环境

- Python ≥ 3.10
- PyTorch ≥ 2.0（GPU 训练建议装 CUDA 轮子）
- NumPy ≥ 1.24

```bash
pip install -r requirements.txt
```

CPU 也能跑，但训练会慢一个数量级以上（约 1 步/秒）；本仓库的性能数据均在 RTX 3090 上测得。

## 快速开始

```bash
# 1) 解压语料（55 MB，xz 压缩后 19 MB）
python -c "import lzma,pathlib; pathlib.Path('data/corpus.txt').write_bytes(lzma.decompress(pathlib.Path('data/corpus.txt.xz').read_bytes()))"

# 2) 训练 tokenizer 并生成 train/val 数组（约 1 分钟，需 4 GB 内存）
python data/prepare_data.py --merges 1200

# 3) 训练（RTX 3090 约 16 分钟）
python train/formal_training.py

# 4) 生成
python train/generate.py
```

## 模型与训练配置

| 项目 | 值 |
| --- | --- |
| 词表 | 13,707（12,506 字 + 1 unk + 1,200 merges） |
| 层数 / 维度 / 头数 | 6 / 192 / 6 |
| 上下文长度 | 256 |
| FFN 隐层 | 4×d = 768 |
| dropout | 0.1 |
| 参数量 | **5,290,944**（embedding 占 49.7%） |
| batch size | 24 |
| 优化器 | AdamW，lr 5e-4，wd 0.01 |
| 调度 | warmup 1,000 步 + cosine → 5e-5 |
| 训练步数 | 23,000（≈ 10 epoch，每 epoch 2,276 步） |
| 随机种子 | 42（`train/formal_training.py` 开头固定） |

结构细节：RoPE 位置编码、pre-LN、`lm_head` 与 token embedding 权重共享、GELU 激活、注意力 dropout 与残差 dropout 分开。

## 语料

`data/corpus.txt`：**19,402,513 字符**，UTF-8，段落之间空一行。

| 体裁 | 代表 |
| --- | --- |
| 白话长篇小说 | 红楼梦、儒林外史、三国演义、西游记、水浒传、封神演义、三言二拍 |
| 文言短篇 | 聊斋志异（499 篇） |
| 编年史 | 资治通鉴（294 卷，只取原文） |
| 经部·史传 | 左传、公羊传、穀梁传、尚书、礼记、仪礼、周礼、易经、尔雅、孝经 |
| 四书 | 论语、孟子、大学、中庸 |
| 诸子 | 老子、庄子、荀子、墨子、孙子兵法 |
| 散文 | 古文观止（222 篇，只取原文） |
| 诗词曲 | 全唐诗、诗经、楚辞、全宋词、花间集、纳兰性德词、元曲、曹操诗集 |
| 蒙学 | 三字经、百家姓、千字文、弟子规、声律启蒙、幼学琼林、增广贤文、朱子家训 |

分词后：15,533,857 token（train 13,980,449 / val 1,553,408），压缩率 1.249 字/token。
语料的组成、清洗规则与来源见 [data/CORPUS.md](data/CORPUS.md)。

## 性能实验

```bash
python bench/train_bs_seq.py    # batch size × sequence length 网格
python bench/kv_cache.py        # KV Cache 的有/无对比
```

结果写入 `results/*.jsonl`（`bench/results/` 下保留了历史结果）。两个脚本都硬编码了模型形状，
换配置时需同步修改 `VOCAB`、`BLOCK` 和 `GPT(...)` 的参数。

### 训练吞吐与显存（5.29M 参数，RTX 3090，fp32）

| batch | seq | tokens | ms/step | tokens/s | 峰值显存 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 8,192 | 40.1 | 204,337 | 2,729 MB |
| 128 | 128 | 16,384 | 66.2 | 247,388 | 5,371 MB |
| 256 | 128 | 32,768 | 127.6 | 256,796 | 10,663 MB |
| 32 | 256 | 8,192 | 44.4 | 184,702 | 3,054 MB |
| 64 | 256 | 16,384 | 79.6 | 205,939 | 6,019 MB |
| 128 | 256 | 32,768 | 153.4 | 213,629 | 11,960 MB |

显存满足 `peak ≈ 84.7 MB + 0.32–0.36 MB/token`：截距正好等于 `5,290,944 × 16 B`（参数 + 梯度 + AdamW 两个状态），
斜率随 seq 增大而上升，对应 attention 的 O(T²) 项。

真实训练吞吐（含 DataLoader）与上表几乎一致：`bs=64/seq=256` 实测 **207,652 tokens/s**（bench 同格 205,939，
差 <1%），说明数据加载不构成瓶颈；`bs=24` 实测 **152,063 tokens/s**，下降来自小 batch 时 GPU 占用率不足。

### KV Cache

| gen | GPU 加速比（bs=16） | 墙钟加速比（bs=16） | 峰值显存 无/有 cache |
| ---: | ---: | ---: | --- |
| 64 | 4.7× | 1.08× | 355 / 180 MB |
| 128 | 5.5× | 0.99× | 464 / 180 MB |
| 256 | 7.0× | 1.24× | 679 / 180 MB |
| 512 | 11.4× | 1.70× | 1,111 / 216 MB |

结论：KV Cache 把生成的 GPU 时间降到 1/11，但端到端墙钟收益有限——每步只算 1 个 token 时，Python 循环与
kernel 启动开销（约 8 ms/step）盖过了计算节省。要拿到真实延迟收益，需要把 decode 循环从 Python 里搬出去。

## 已知限制

- **验证集与训练集同源**：按 256-token 块从全语料随机划分（`seed=42`），同一本书会同时出现在两侧；
  衡量真实泛化能力需要按书切分（例如整本《西游记》留作验证）。
- **上下文较短**：`block_size=256`，约 320 字，长程结构（人物归属、引号闭合）仍会失稳。
- **生成是 launch-bound**：见上表，小 batch 下墙钟加速比接近 1。
- **性能数据基于单卡、单次运行、fp32**：未启用 TF32/AMP，有效算力约 8 TFLOPS（fp32 峰值 35.6 TFLOPS，MFU ≈ 23%）。

## 数据来源与许可

所有语料均为公版古籍（明清小说、经史子集、唐诗宋词元曲），分别取自
[chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)、
[hanchuancaolu](https://github.com/xp44mm/hanchuancaolu)、
[zizhitongjian](https://github.com/JY0284/zizhitongjian) 等公开仓库，繁体已统一转为简体。
具体来源与清洗步骤见 [data/CORPUS.md](data/CORPUS.md)。
