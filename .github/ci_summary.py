"""CI report: new failures (pytest.xml) and known failures that pass by now (known.xml).

Writes the job summary and one annotation per list; annotations are readable through the
public API without login (check-runs/<job id>/annotations)."""
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def node_id(classname, name):
    # junit classname is "tests.test_mod" or "tests.test_mod.TestClass"
    parts = classname.split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if Path(path).is_file():
            return "::".join([path, *parts[cut:], name])
    return f"{classname}::{name}"


def outcomes(path):
    if not os.path.exists(path):
        return None
    out = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        bad = any(c.tag in ("failure", "error") for c in tc)
        skipped = any(c.tag == "skipped" for c in tc)
        out[node_id(tc.get("classname") or "", tc.get("name") or "")] = (
            "fail" if bad else ("skip" if skipped else "pass"))
    return out


summary = []
for title, path, want, level in (
        ("New failures", "pytest.xml", "fail", "error"),
        ("Known failures that pass now (remove from .github/known_failures.txt)", "known.xml", "pass", "notice")):
    result = outcomes(path)
    if result is None:
        summary.append(f"### {title}: no report\n")
        continue
    hits = sorted(n for n, s in result.items() if s == want)
    summary.append(f"### {title}: {len(hits)}\n")
    if hits:
        summary += ["```", *hits, "```", ""]
        # workflow command: one annotation, lines joined with %0A
        print(f"::{level} title={title} ({len(hits)})::" + "%0A".join(hits))

target = os.environ.get("GITHUB_STEP_SUMMARY")
if target:
    with open(target, "a", encoding="utf-8") as fh:
        fh.write("\n".join(summary) + "\n")
else:
    print("\n".join(summary))
