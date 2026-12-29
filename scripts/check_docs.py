"""Offline checks for onboarding instructions, relative links and benchmark figures."""
import ast
import csv
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as et

ROOT = Path(__file__).resolve().parents[1]


def check_links(path):
    data = path.read_text(encoding="utf-8")
    for raw in re.findall(r'(?:href="|src="|\]\()([^")]+)', data):
        link = urlsplit(raw)
        if link.scheme or link.netloc:
            continue
        target = (path.parent / unquote(link.path)).resolve() if link.path else path
        if not target.is_relative_to(ROOT) or not target.exists():
            raise ValueError(f"{path.name} has a broken link to {raw}")
        if link.fragment and target.suffix == ".md":
            heads = re.findall(r'^#+ (.*)$', target.read_text(encoding="utf-8"), re.M)
            anchors = {re.sub(r'[^\w -]', '', h.lower()).replace(' ', '-') for h in heads}
            if unquote(link.fragment) not in anchors:
                raise ValueError(f"{path.name} has a broken anchor in {raw}")
    if data.count('```') % 2:
        raise ValueError(f"Unbalanced code block in {path.name}")
    return data


def check_showcase(data):
    """The opening illustration must work as a standalone image in both languages."""
    intro = data.split("\n## ", 1)[0]
    if 'src="assets/banner.svg"' not in intro:
        raise ValueError("Missing AgentRender banner")
    if 'promo_preview.webp' in intro or '.mp4' in intro:
        raise ValueError("Legacy video in the README introduction")


def check_banner():
    if __package__:
        from .generate_banner_svg import BANNER, generate
    else:
        from generate_banner_svg import BANNER, generate

    source = BANNER.read_text(encoding="utf-8")
    if source != generate():
        raise ValueError("Run python scripts/generate_banner_svg.py to refresh the banner")
    root = et.fromstring(source)
    if "prefers-reduced-motion" not in source or root.find("{*}title") is None:
        raise ValueError("Banner needs a title and a reduced-motion fallback")
    ids = {node.get("id") for node in root.iter() if node.get("id")}
    for node in root.iter():
        if node.tag.endswith("}script"):
            raise ValueError("The README banner cannot depend on JavaScript")
        for key, value in node.attrib.items():
            if key.endswith("href") and (not value.startswith("#") or value[1:] not in ids):
                raise ValueError(f"Invalid banner reference {value}")
    for target in re.findall(r"url\(#([^)]+)\)", source):
        if target not in ids:
            raise ValueError(f"Missing banner definition {target}")


def snippets(data):
    blocks = re.findall(r'^```(bash|python)\n(.*?)^```', data, re.M | re.S)
    for language, src in blocks:
        if language == "python":
            ast.parse(src)
        else:
            subprocess.run(["bash", "-n"], input=src, text=True, check=True)
    if {language for language, src in blocks} != {"bash", "python"}:
        raise ValueError("Missing onboarding code")
    return blocks


def check_figure():
    with (ROOT/"docs/alpha2-timings.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = []
    for tier in ("strict", "balanced", "relaxed"):
        expected.append("1.00×")
        for version in ("baseline", "candidate"):
            group = [r for r in rows if r["engine"] == "Blender" and r["workload"] == "png"
                     and r["reference"] == "native" and r["candidate"] == version and r["profile"] == tier]
            if (len(group) != 2 or len({r["scene"] for r in group}) != 2
                    or any(r["pairs"] != "10" or r["passed"] != "10" for r in group)):
                raise ValueError(f"Incomplete benchmark for {version} {tier}")
            native, candidate = [sum(float(r[key])*int(r["pairs"]) for r in group)
                                 for key in ("reference_mean_ms", "candidate_mean_ms")]
            expected.append(f"{native/candidate:.2f}×")
    root = et.parse(ROOT/"assets/optix-timing.svg")
    labels = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")
              if re.fullmatch(r"\d+\.\d\d×", t.text or "")]
    if labels != expected:
        raise ValueError(f"Chart labels {labels} differ from the published numbers {expected}")


def check_validation():
    """Validate per-scene denominators and suppress ratios for any failed group."""
    with (ROOT/"docs/alpha3-timings.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    tiers = ("strict", "balanced", "relaxed")
    expected = {}
    for scene in ("classroom", "bmw27_gpu"):
        for tier in tiers:
            for arm in ("persistent", "baseline", "candidate"):
                expected["blender", "png", scene, tier, arm] = (10, "native")
            for workload, n in (("shm_views", 8), ("shm_edit", 2)):
                expected["blender", workload, scene, tier, "candidate"] = (n, "baseline")
        expected["blender", "shm_animation", scene, "relaxed", "candidate"] = (2, "baseline")
    for scene in ("Interior", "Interior_Lightmass"):
        for arm in ("baseline", "candidate"):
            expected["ue", "export", scene, "exact", arm] = (18, "native")
            for tier in tiers:
                expected["ue", "rerender", scene, tier, arm] = (12, "native")
    for row in rows:
        key = tuple(row[k] for k in ("engine", "workload", "scene", "tier", "arm"))
        n = int(row["n"])
        if expected.pop(key, None) != (n, row["reference"]):
            raise ValueError(f"Unexpected or duplicate row {key}")
        counts = [int(row["passed"])]
        if row["workload"] == "rerender":
            counts.append(int(row["repeat_passed"]))
        if any(c < 0 or c > n for c in counts):
            raise ValueError(f"Impossible pass count {key}")
        for label in ("reference", "arm"):
            mean, p50, p95 = [float(row[label+suffix]) for suffix in ("_ms", "_p50_ms", "_p95_ms")]
            if not (0 < mean < float("inf") and 0 < p50 <= p95 < float("inf")):
                raise ValueError(f"Invalid timing {key}")
        if min(counts) < n:
            if row["speedup"]:
                raise ValueError(f"Unqualified speedup {key}")
        elif not abs(float(row["reference_ms"])/float(row["arm_ms"]) - float(row["speedup"])) < 0.0001:
            raise ValueError(f"Incorrect speedup {key}")

    if expected:
        raise ValueError(f"Missing timing rows {sorted(expected)}")
    check_readme_timings([r for r in rows if r["arm"] == "candidate" and r["reference"] == "native"])


def check_readme_timings(rows):
    """Check reported time ratios separately from the quality-qualified CSV field."""
    def timings(group):
        n = sum(int(r["n"]) for r in group)
        native, current = [sum(int(r["n"])*float(r[key]) for r in group)/n
                           for key in ("reference_ms", "arm_ms")]
        return f"{native:.2f} ms", f"{current:.2f} ms", f"**{native/current:.2f}×**"

    required = []
    for tier in ("strict", "balanced", "relaxed"):
        group = [r for r in rows if r["workload"] == "rerender" and r["tier"] == tier]
        counts = [sum(int(r[k]) for r in group) for k in ("n", "repeat_passed", "passed")]
        if counts != [24, 0, 0]:
            raise ValueError(f"Update the README quality note for {tier}")
    required.append("0/24")
    for scene in ("Interior", "Interior_Lightmass"):
        trials = {r["tier"]: r for r in rows if r["workload"] == "rerender" and r["scene"] == scene}
        if timings([trials["balanced"]]) != timings([trials["relaxed"]]):
            raise ValueError("Separate the balanced and relaxed timing rows")
        for tier, label in (("strict", "strict"), ("balanced", "balanced / relaxed")):
            required.append(" | ".join((scene, label, *timings([trials[tier]]))))
    for tier in ("strict", "balanced", "relaxed"):
        frames = [r for r in rows if r["workload"] == "png" and r["tier"] == tier]
        required.append(" | ".join((tier, *timings(frames), "20/20")))
    required.extend(timings([r for r in rows if r["workload"] == "export"]))
    for name in ("README.md", "README_CN.md"):
        data = (ROOT/name).read_text(encoding="utf-8")
        for entry in required:
            if entry not in data:
                raise ValueError(f"{name} missing measured result {entry}")


if __name__ == "__main__":
    english, chinese = (check_links(ROOT/name) for name in ("README.md", "README_CN.md"))
    for data in (english, chinese):
        check_showcase(data)
    if snippets(english) != snippets(chinese):
        raise ValueError("English and Chinese quick starts differ")
    for name in ("TODO.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md", "docs/VALIDATION.md",
                 "docs/LOCAL_BUILDS.md", "docs/RELEASE_5_3_ALPHA_2.md", "docs/LINUX_NVIDIA.md"):
        check_links(ROOT/name)
    check_banner()
    et.parse(ROOT/"assets/agent-render.svg")
    check_figure()
    check_validation()
    print("Documentation links, code samples and benchmark labels passed")
