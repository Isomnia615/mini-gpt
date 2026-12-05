# 语料说明

## 组成

| 部分 | 内容 | 字符数（含标题/空行） |
| --- | --- | ---: |
| 小说 | 《红楼梦》120 回 | 870,195 |
| 小说 | 《儒林外史》56 回 | 335,453 |
| 小说 | 《三国演义》120 回 | 597,608 |
| 小说 | 《西游记》100 回 | 722,129 |
| 小说 | 《水浒传》120 回 | 887,709 |
| 附录 | 《唐诗三百首》366 首、<br>《诗经》305 篇、《宋词三百首》280 首 | 108,140 |
| 合计 |  | **3,521,239** |

- 文件：`data/corpus.txt`，UTF-8，约 10.5 MB。
- 顺序：`红楼梦` → `儒林外史` → `三国演义` → `西游记` → `水浒传` → `附录：古典文学选读`，
  后三本各以一个书名行开头，方便后续按需裁剪。
- 回目单独一行，段间空一行；共 516 回。

## 来源

- 《红楼梦》120 回、附录：沿用上一版。
  红楼梦来自 <https://github.com/EaconTang/gitbook-hongloumeng> 的 `ch_cgb/001.md`–`120.md`；
  唐诗/诗经/宋词来自 <https://github.com/chinese-poetry/chinese-poetry>。
- 《儒林外史》56 回：沿用上一版，来自 <https://ynyn34.com/guwen/rulinwaishi/> 等。
- 《三国演义》120 回：<http://www.zggdwx.com/sanguo.html>（第 1–120 回）。
- 《西游记》100 回：<http://www.zggdwx.com/xiyou.html>。
- 《水浒传》120 回：<http://www.zggdwx.com/shuihu.html>。
- 交叉校对：<https://github.com/tennessine/corpus> 的四大名著 txt，
  只用于比对缺字和替换三国第十九回那段乱码。

## 清洗

1. 删去源站给生僻字加的形音说明，例如
   `□「音“此”，字形左“足”右“此”，踩之意」`（水浒 30 处）——只留 `□` 占位。
   三国另有 14 处 `【左玄右旅去方】` 这类字形说明，其中 9 处按描述还原为
   `玈`、`艨`、`艟`，剩下的 5 处（孙□）字库无此字，也留 `□`。
2. 按上下文补回缺字：三国里被写成 `?` 的 82 处（祎、惇、郃、唬、亹、躄、磾、邠、墨），
   三国的 1 处 `□`（搨）和被写成拼音的 16 处（飞、倒、流、失、床、药、倾、欲），
   西游记的 4 处 `□`（箓、爊）。
3. 三国第十九回“白门楼”一段：多个电子本（zggdwx、tennessine）到这里都是乱码，
   改用另一份电子本的同段整段替换。
4. 清掉 HTML 实体（`&nbsp;`、`&#160;`、`&quot;`）和少量圈码/注音符号等杂符号。
5. 水浒传另有 87 处缺字被字母替换（如 `风liu`、`推dao`），无法可靠还原，只删掉字母。
6. 水浒传的 `「」` 引号统一成 `“”`，`∶` 统一成 `：`。

清洗后仍保留 73 个 `□`（确实无法确定的生僻字），占全文 0.002%。

脚本：`data/build_corpus.py`（拼装 + 上述清洗），原始文本在
`data/_src/base/` 与 `data/_src/zggdwx/`。

## 数据规格

| 项目 | 数值 |
| --- | ---: |
| BPE merges | 1,200 |
| 初始字符表 | 6,555 |
| vocab_size | 7,756 |
| 总 token 数 | 2,700,321 |
| 训练 token 数 | 2,430,241 |
| 验证 token 数 | 270,080 |
| 压缩率 | 1.304 字/token |
| train_data.npy | 19.4 MB |
| val_data.npy | 2.16 MB |
| tokenizer.json | 138 KB |

merges 数的取舍（同一份 3.52M 语料，只训练一次到 1600 merges 后取各点）：

| merges | vocab | tokens | 字/token | 每多 1 个 merge 省下的 token |
| ---: | ---: | ---: | ---: | ---: |
| 800 | 7,356 | 2,786,975 | 1.263 | — |
| 1000 | 7,556 | 2,740,052 | 1.285 | 235 |
| 1200 | 7,756 | 2,700,321 | 1.304 | 199 |
| 1600 | 8,156 | 2,635,717 | 1.336 | 162 |

1200 之后边际收益掉到 200 token/merge 以下，而每个词条要多占一份 embedding 参数，
因此取 1200：序列比 800 merges 短 3.1%，词表只多 400。

新词条的使用频次也健康：1200 个新词条出现次数中位数 326，少于 10 次的只有 2 个。

模型结构不变：`d_model=128`、`layers=4`、`head=4`、`block_size=128`、`batch_size=16`，
参数量约 **1.78M**（vocab 6609 时是 1.63M）。

训练/验证集按 128-token 块随机划分（`seed=42`），六部分语料都会同时出现在训练集和验证集中。

## 重新生成

```powershell
python data/build_corpus.py            # 从 data/_src 拼出 data/corpus.txt
python data/eval_merges.py             # 比较 800/1000/1200/1600 merges 的压缩率
python data/prepare_data.py --merges 1200
```

`prepare_data.py` 会重新生成 `corpus_clean.txt`、`tokenizer.json`、`train_data.npy`、
`val_data.npy` 和 `meta.json`。

## tokenizer 训练

`tokenizer/bpe.py` 原来的实现在每一步都对整条序列重新统计、重新合并，
3.5M 字 × 1200 merges 要跑几个小时；现在 `BPETokenizer.train` 对长文本自动走
`_train_fast`：数组 + 双向链表表示序列，相邻对计数增量更新，配惰性堆取最大值，
只遍历出现较少的一侧。语义与原地实现一致（同一份 1.31M 语料、800 merges，
两者都得到 vocab 6609 / 983,929 tokens），3.5M 字 1200 merges 约 10 秒。

## 注意

旧 tokenizer / checkpoint 的 `vocab_size=6609`，与新语料的 `7756` 不兼容，
不能接着旧权重训练，需要从头训练模型。

备份：

- `data/backup_before_3.5m/`：1.31M 字符版本（红楼梦 + 儒林外史 + 附录）及
  vocab 6609 的 tokenizer / npy。
- `data/backup_before_1.3m/`：943,756 字符版本及配套数据。
- `data/backup_before_120/`：最早的前 40 回语料及配套数据。
