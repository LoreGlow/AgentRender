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


if __name__ == "__main__":
    if snippets(check_links(ROOT/"README.md")) != snippets(check_links(ROOT/"README_CN.md")):
        raise ValueError("English and Chinese quick starts differ")
    for name in ("TODO.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md", "docs/VALIDATION.md",
                 "docs/LOCAL_BUILDS.md", "docs/RELEASE_5_3_ALPHA_2.md", "docs/LINUX_NVIDIA.md"):
        check_links(ROOT/name)
    et.parse(ROOT/"assets/agent-render.svg")
    check_figure()
    check_validation()
    print("Documentation links, code samples and benchmark labels passed")
