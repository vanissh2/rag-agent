"""crawler.py —— 维基百科语料采集（RAG 学习项目用）"""
import os
import random
import re
import time

import requests

API_URL = "https://zh.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "RAG-Learning-Bot/1.0 (educational project)"}
OUTPUT_FILE = "data/corpus_4.txt"
FAILED_FILE = "data/failed.txt"      # ★ 失败词条清单
SEP = "\n" + "=" * 50 + "\n\n"


def fetch_wiki(keyword: str, max_retries: int = 4) -> tuple[str, str]:
    """通过维基百科 API 获取词条纯文本正文。返回 (正文, 实际标题)。"""
    params = {
        "action": "query",
        "format": "json",
        "titles": keyword,
        "prop": "extracts",
        "explaintext": True,
        "redirects": True,
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=15)

            # ★ 429 限流：长退避，等限流窗口过去
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 30 * attempt))
                print(f"    ⏳ 被限流(429)，等待 {wait}s 后重试（第 {attempt}/{max_retries} 次）")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()["query"]

            title = keyword
            for rd in data.get("redirects", []) or []:
                title = rd["to"]

            page = next(iter(data["pages"].values()))
            if "missing" in page or "invalid" in page:
                return "", title
            return page.get("extract", ""), title
        except Exception as e:
            if attempt == max_retries:
                print(f"    ✗ 重试 {max_retries} 次仍失败: {e}")
                return "", keyword
            time.sleep(2 * attempt)   # 普通错误：短退避 2s, 4s, 6s
    return "", keyword


def load_existing_titles(path: str) -> set[str]:
    """扫描已有语料文件，返回已成功爬取的词条名集合。"""
    titles = set()
    if not os.path.exists(path):
        return titles
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"词条：(.+)", line)
            if m:
                titles.add(m.group(1).strip())
    return titles


def load_failed_list(path: str) -> list[str]:
    """读取上次失败的词条清单。"""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_failed_list(path: str, failed: list[str]):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(failed))


def crawl_keywords(keywords: list[str], output_file: str = OUTPUT_FILE,
                   failed_file: str = FAILED_FILE):
    """批量获取词条，追加保存。失败的词条记入清单，下次运行自动优先补爬。"""
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    done = load_existing_titles(output_file)
    # ★ 合并策略：上次失败的 + 本次关键词表，去重后保持原顺序
    prev_failed = load_failed_list(failed_file)
    todo = list(dict.fromkeys(prev_failed + keywords))

    still_failed = []          # 本次跑完仍失败的
    stats = {"success": 0, "skipped": 0, "failed": 0}

    with open(output_file, "a", encoding="utf-8") as f:
        for i, kw in enumerate(todo, 1):
            if kw in done:
                print(f"[{i}/{len(todo)}] 跳过（已成功）: {kw}")
                stats["skipped"] += 1
                continue

            print(f"[{i}/{len(todo)}] 正在获取: {kw}")
            text, real_title = fetch_wiki(kw)

            if not text or len(text) < 100 or "可以指" in text[:80]:
                print(f"    ✗ 无有效内容")
                still_failed.append(kw)     # ★ 记入失败清单
                stats["failed"] += 1
            else:
                f.write(f"词条：{real_title}\n{text}{SEP}")
                f.flush()
                done.add(kw)
                stats["success"] += 1
                print(f"    ✓ {real_title}: {len(text)} 字符")

            # ★ 限流规避：每爬 10 条长休一次，让限流窗口重置
            if i % 10 == 0:
                rest = 15 + random.random() * 5
                print(f"    💤 已爬 {i} 条，长休 {rest:.0f}s 避免限流…")
                time.sleep(rest)
            else:
                time.sleep(1.5 + random.random() * 2)

    save_failed_list(failed_file, still_failed)
    print(f"\n完成。成功 {stats['success']} / 跳过 {stats['skipped']} / "
          f"失败 {stats['failed']}")
    if still_failed:
        print(f"仍失败的词条已记入 {failed_file}，再次运行本脚本会自动只补爬这些：")
        print("  " + "、".join(still_failed))


if __name__ == "__main__":
    keywords = [
    # ── 第一组：河流横向对比（跨实体比较题的地基）──
    # 黄河已在库中，这 5 条构成"中国主要河流"实体簇
    "长江", "珠江", "淮河", "海河", "辽河", "黑龙江",
    "京杭大运河", "都江堰",

    # ── 第二组：黄河支流与水利枢纽（三段跳链的中间实体）──
    # 支撑"某支流汇入干流处的城市属于哪个省"这类链式题
    "渭河", "汾河", "湟水", "洮河",
    "小浪底水利枢纽", "三门峡水利枢纽", "刘家峡水电站", "龙羊峡水电站",
    "壶口瀑布",

    # ── 第三组：沿黄城市（地理归属跳转的落点，链式题第二跳的答案载体）──
    "兰州", "银川", "呼和浩特", "西安", "太原", "郑州", "洛阳", "开封", "济南", "东营",
    "青海省", "四川省", "甘肃省", "宁夏回族自治区", "内蒙古自治区",
    "陕西省", "山西省", "河南省", "山东省",

    # ── 第四组：黄河历史与灾害（时间线题 + 检索词错位题）──
    # 支撑"'三年两决口'指哪条河"这类需要语义改写的题
    "黄河改道", "铜瓦厢决口", "花园口决堤", "贾让", "潘季驯", "王景治河",
    "黄河大堤", "地上河",

    # ── 第五组：相近但无关的干扰实体（检验检索抗噪能力）──
    # 这些词条与黄河共享大量词汇（河、水、堤、流域），是最真实的检索干扰源
    "黄海", "淮海战役", "河姆渡文化", "黄河站", "黄土地",
    "湄公河", "恒河", "尼罗河",
    ]
    crawl_keywords(keywords)
