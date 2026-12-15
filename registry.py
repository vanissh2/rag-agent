"""registry.py —— Agent Skills 注册器（渐进式披露）"""
import re
import sys
from pathlib import Path

SKILLS_DIR = Path(__file__).parent / "skills"


def _parse_frontmatter(text: str):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2)


class SkillRegistry:
    def __init__(self, root: Path = SKILLS_DIR):
        self.skills = {}
        if not root.exists():
            return
        for d in sorted(root.iterdir()):
            f = d / "SKILL.md"
            if not f.exists():
                continue
            meta, body = _parse_frontmatter(f.read_text(encoding="utf-8"))
            if "name" not in meta:
                continue
            self.skills[meta["name"]] = {"meta": meta, "body": body, "path": d}

    def render_index(self) -> str:
        """第 1 层披露：只暴露『动态』技能的元数据"""
        dyn = [s for s in self.skills.values()
               if s["meta"].get("bind", "dynamic") == "dynamic"]
        if not dyn:
            return ""
        lines = ["可按需加载的技能："]
        for s in dyn:
            lines.append(f"- {s['meta']['name']}: {s['meta'].get('description', '')}")
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """第 2 层披露：完整正文"""
        s = self.skills.get(name)
        if not s:
            raise KeyError(f"skill 不存在: {name}")
        return f"# 技能：{name}\n{s['body']}"


REGISTRY = SkillRegistry()


def load_static(name: str) -> str:
    """静态绑定用：技能缺失时降级为空串，不阻断主流程"""
    try:
        return REGISTRY.load(name)
    except KeyError:
        print(f"[skills] 静态技能 {name} 缺失，跳过", file=sys.stderr)
        return ""
