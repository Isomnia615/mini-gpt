"""拼装训练语料：红楼梦 + 儒林外史 + 三国演义 + 西游记 + 水浒传 + 附录。

输入：
    data/_src/base/corpus_1.31m.txt              1.31M 版本的语料（红楼/儒林/附录）
    data/_src/zggdwx/{sanguo,xiyou,shuihu}.txt   新抓取的三部小说

输出：
    data/corpus.txt

格式约定（与 1.31M 版本一致）：书名单独一行；回目单独一行；段落之间空一行。

清洗规则：
    - 删去源站给生僻字加的形音说明（形如 □「音“此”，字形左“足”右“此”」），
      只留 □ 占位；
    - 三国演义第十九回有一段在多家电子本里都是乱码，改用另一份电子本的同段；
    - 三国演义里被替换成 “?” 的缺字按上下文补回（祎/惇/郃/唬/亹/躄/磾/邠 等）；
    - 西游记、水浒传中少数几处 □ 也按上下文补回（见 BOOK_CHAR_FIXES）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SRC = DATA_DIR / "_src"

BASE = SRC / "base" / "corpus_1.31m.txt"
BOOKS = [
    ("sanguo", "三国演义", 120),
    ("xiyou", "西游记", 100),
    ("shuihu", "水浒传", 120),
]

HEAD_RE = re.compile(r"^第[一二三四五六七八九十百零〇0-9]+[\s\u3000]*回")
NOTE_RE = re.compile(r"□「[^」]{2,80}」")
HTML_ENTITIES = {"&nbsp;": "", "&quot;": "”", "&amp;": "&", "&lt;": "《", "&gt;": "》", "&#160;": ""}
# 源本里极少量无法还原的杂符号（圈码、注音符号、竖线、圆点）
NOISE_RE = re.compile(r"[⒈-⒛①②③④⑤⑥⑦⑧⑨⑩|ㄅ-ㄩ●]")

# 三国演义第十九回“白门楼”一段：源站文本从“并无挂念”之后整段变成乱码，
# 这里用另一份电子本（tennessine/corpus）的同段替换。
SANGUO_PARAGRAPH_BAD = "曹操入城，即传令退了所决之水"
SANGUO_PARAGRAPH_FIX = (
    "曹操入城，即传令退了所决之水，出榜安民；一面与玄德同坐白门楼上。"
    "关、张侍立于侧，提过擒获一干人来。吕布虽然长大，却被绳索捆作一团，"
    "布叫曰：“缚太急，乞缓之！”操曰：“缚虎不得不急。”布见侯成、魏续、宋宪皆立于侧，"
    "乃谓之曰：“我待诸将不薄，汝等何忍背反？”宪曰：“听妻妾言，不听将计，何谓不薄？”"
    "布默然。须臾，众拥高顺至。操问曰：“汝有何言？”顺不答。操怒命斩之。"
    "徐晃解陈宫至。操曰：“公台别来无恙！”宫曰：“汝心术不正，吾故弃汝！”"
    "操曰：“吾心不正，公又奈何独事吕布？”宫曰：“布虽无谋，不似你诡诈奸险。”"
    "操曰：“公自谓足智多谋，今竟何如？”宫顾吕布曰：“恨此人不从吾言！若从吾言，未必被擒也。”"
    "操曰：“今日之事当如何？”宫大声曰：“今日有死而已！”"
    "操曰：“公如是，奈公之老母妻子何？”宫曰：“吾闻以孝治天下者，不害人之亲；"
    "施仁政于天下者，不绝人之祀。老母妻子之存亡，亦在于明公耳。吾身既被擒，请即就戮，并无挂念。”"
    "操有留恋之意。宫径步下楼，左右牵之不住。操起身泣而送之。宫并不回顾。"
    "操谓从者曰：“即送公台老母妻子回许都养老。怠慢者斩。”宫闻言，亦不开口，伸颈就刑。"
    "众皆下泪。操以棺椁盛其尸，葬于许都。后人有诗叹之曰：“生死无二志，丈夫何壮哉！"
    "不从金石论，空负栋梁材。辅主真堪敬，辞亲实可哀。白门身死日，谁肯似公台！”"
)

# (前文, 补字, 后文)；每条的前后文必须唯一
SANGUO_HOLES = [
    ("却反来", "唬", "吓"),
    ("", "唬", "得玄德面如土色"),
    ("", "唬", "得刘岱、王忠在马上发颤"),
    ("", "唬", "得庞统魂飞魄散"),
    ("", "唬", "得玄德魂不附体"),
    ("", "唬", "得邓艾弃甲丢盔"),
    ("", "唬", "得师、邓二人汗流遍身"),
    ("今受惊", "唬", "。吾想汝等父母"),
    ("皆得", "躄", "疾，请辂卜之"),
    ("太守刘", "邠", "，捕七人罪之"),
    ("刘", "邠", "不信，请辂至府"),
    ("刘", "邠", "大惊，遂待为上宾"),
    ("张", "郃", "同守东川"),
    ("又差夏侯", "惇", "领兵三万"),
    ("金日", "磾", "之后"),
    ("铜印", "墨", "组绶"),
    ("惑其心哉!", "郃", "虽不才"),
    ("夏侯", "惇", "奉曹操命"),
    ("正遇夏侯", "惇", "大军围住"),
    ("夏侯", "惇", "入城，救灭遗火"),
    ("夏侯", "惇", "押耿、韦二人"),
    ("夏侯", "惇", "尽杀五家老小宗族"),
    ("令张", "郃", "、夏侯渊各据险要"),
    ("南郑。张", "郃", "来见曹洪"),
    ("不敢轻进。”张", "郃", "大笑曰"),
    ("不可轻敌。”张", "郃", "曰：“人皆怕张飞"),
    ("若何？”", "郃", "曰：“甘当军令"),
    ("文状，张", "郃", "进兵"),
]

# 剩下的缺字都在“金祎”一段，全部是“祎”
SANGUO_REMAINING = "祎"
SANGUO_REMAINING_COUNT = 23

BOOK_CHAR_FIXES = [
    ("皆垂头□翼", "皆垂头搨翼"),          # 三国演义 第二十二回
    ("宝□名书千纪寿", "宝箓名书千纪寿"),    # 西游记 第七回
    ("受□承恩在玉京", "受箓承恩在玉京"),    # 西游记 第七回
    ("炒鸭□鸡日日丰", "炒鸭爊鸡日日丰"),    # 西游记 第九回
    ("几卷超生□", "几卷超生箓"),          # 西游记 第十二回
]

# 源站遇到打不出来的字时会写“【左玄右旅去方】”这类字形说明
IDS_FIXES = [
    ("【左玄右旅去方】", "玈"),   # 三国演义 第八十回（玈弓、玈矢）
    ("【舟冓】", "艨"),          # 三国演义 第七十五回（艨艟战船）
    ("【舟鹿】", "艟"),
    ("【上雨下单】", "□"),        # 三国演义 第一百二十回 孙□，字库无此字，留占位
]


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def apply_hole_fixes(text: str) -> str:
    # “辂??而谈”是两个连续的缺字
    text = text.replace("辂??而谈", "辂亹亹而谈")
    for before, ch, after in SANGUO_HOLES:
        old = before + "?" + after
        count = text.count(old)
        if count != 1:
            raise ValueError(f"缺字上下文不唯一：{old!r} 出现 {count} 次")
        text = text.replace(old, before + ch + after)
    return text


def clean_sanguo(text: str) -> str:
    start = text.find(SANGUO_PARAGRAPH_BAD)
    if start < 0:
        raise ValueError("找不到需要替换的乱码段")
    end = text.find("\n\n", start)
    text = text[:start] + SANGUO_PARAGRAPH_FIX + text[end:]

    text = apply_hole_fixes(text)

    left = text.count("?")
    if left != SANGUO_REMAINING_COUNT:
        ctx = [text[max(0, m.start() - 8): m.start() + 8] for m in re.finditer(r"\?", text)]
        raise ValueError(f"剩余 ? 数量 {left}，预期 {SANGUO_REMAINING_COUNT}：{ctx}")
    text = text.replace("?", SANGUO_REMAINING)
    return text


# 源站的个别字被替换成了拼音/字母：三国里只有这 16 处，可按上下文还原
PINYIN_MAP = {
    "fei": "飞",
    "dao": "倒",
    "liu": "流",
    "shi": "失",
    "chuang": "床",
    "yao": "药",
    "qing": "倾",
    "yu": "欲",
}


def fix_pinyin(text: str) -> str:
    def repl(match: re.Match) -> str:
        word = match.group()
        if word not in PINYIN_MAP:
            raise ValueError(f"未知的拼音缺字：{word!r}")
        return PINYIN_MAP[word]

    return re.sub(r"[A-Za-z]+", repl, text)


def clean_book(text: str, key: str) -> str:
    for entity, repl in HTML_ENTITIES.items():
        text = text.replace(entity, repl)
    # 水浒传用 “∶” 当冒号，统一成 “：”
    text = text.replace("∶", "：")
    if key == "sanguo":
        text = fix_pinyin(text)
    else:
        # 水浒传另有八十余处缺字被字母替换，无法还原，直接去掉字母
        text = re.sub(r"[A-Za-z]+", "", text)
    text = NOISE_RE.sub("", text)
    text = NOTE_RE.sub("□", text)
    if key == "sanguo":
        for old, new in IDS_FIXES:
            text = text.replace(old, new)
        text = clean_sanguo(text)
    # 水浒传后半部分用「」当引号，统一成 “”
    text = text.replace("「", "“").replace("」", "”")
    return text


def load_base() -> tuple[str, str, str]:
    base = normalize(BASE.read_text(encoding="utf-8"))
    marker_b = "\n儒林外史\n\n第一回 "
    marker_c = "\n附录：古典文学选读\n"
    i_b = base.find(marker_b)
    i_c = base.find(marker_c)
    if i_b < 0 or i_c < 0 or i_c < i_b:
        raise ValueError("基础语料里找不到 儒林外史 / 附录 的分界")
    return base[:i_b], base[i_b + 1:i_c], base[i_c + 1:]


def load_book(key: str, title: str, chapters: int) -> str:
    text = normalize((SRC / "zggdwx" / f"{key}.txt").read_text(encoding="utf-8"))
    text = clean_book(text, key)

    for old, new in BOOK_CHAR_FIXES:
        if old in text:
            text = text.replace(old, new)

    heads = [line for line in text.splitlines() if HEAD_RE.match(line.strip())]
    if len(heads) != chapters:
        raise ValueError(f"{title} 回目数为 {len(heads)}，预期 {chapters}")

    for bad in ("?", "【", "щ", "&nbsp", "∶"):
        if bad in text:
            raise ValueError(f"{title} 仍含异常字符 {bad!r}")

    if not text.startswith(title):
        raise ValueError(f"{title} 缺少书名行")
    return text


def main() -> None:
    honglou, rulin, appendix = load_base()
    sections = [("红楼梦", honglou), ("儒林外史", rulin)]
    for key, title, chapters in BOOKS:
        sections.append((title, load_book(key, title, chapters)))
    sections.append(("附录：古典文学选读", appendix))

    corpus = "\n\n".join(part.strip("\n") for _, part in sections) + "\n"
    corpus = normalize(corpus)
    (DATA_DIR / "corpus.txt").write_text(corpus, encoding="utf-8", newline="\n")

    print(f"{'部分':<12}{'字符数':>10}")
    total = 0
    for name, part in sections:
        n = len(part)
        total += n
        print(f"{name:<12}{n:>10,}")
    print(f"{'合计':<12}{len(corpus):>10,}")
    print(
        "回目总数：",
        len(re.findall(r"^第[一二三四五六七八九十百零〇0-9]+[\s\u3000]*回", corpus, re.M)),
    )
    print("□ 占位：", corpus.count("□"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
