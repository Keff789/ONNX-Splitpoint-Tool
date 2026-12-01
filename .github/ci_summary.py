"""Job summary: new failures (pytest.xml) and known failures that pass by now (known.xml)."""
import os
import xml.etree.ElementTree as ET


def outcomes(path):
    if not os.path.exists(path):
        return None
    out = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        node = tc.get("classname").replace(".", "/") + ".py::" + tc.get("name")
        bad = any(c.tag in ("failure", "error") for c in tc)
        skipped = any(c.tag == "skipped" for c in tc)
        out[node] = "fail" if bad else ("skip" if skipped else "pass")
    return out


for title, path, want in (("New failures", "pytest.xml", "fail"),
                          ("Known failures that pass now (remove from .github/known_failures.txt)", "known.xml", "pass")):
    result = outcomes(path)
    if result is None:
        print(f"### {title}: no report\n")
        continue
    hits = sorted(n for n, s in result.items() if s == want)
    print(f"### {title}: {len(hits)}\n")
    if hits:
        print("```")
        print("\n".join(hits))
        print("```\n")
