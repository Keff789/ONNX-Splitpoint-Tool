"""CI report: new failures (pytest.xml) and known failures that pass by now (known.xml).

Writes the job summary and one annotation per list; annotations are readable through the
public API without login (check-runs/<job id>/annotations)."""
import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def node_id(classname, name):
    # junit classname is "tests.test_mod" or "tests.test_mod.TestClass"; a module that
    # fails at import has an empty classname and the module as name
    if not classname:
        classname, name = name, ""
    parts = classname.split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if Path(path).is_file():
            return "::".join([path, *parts[cut:], *([name] if name else [])])
    return f"{classname}::{name}"


def outcomes(path):
    if not os.path.exists(path):
        return None
    out = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        bad = any(c.tag in ("failure", "error") for c in tc)
        skipped = any(c.tag == "skipped" for c in tc)
        node = node_id(tc.get("classname") or "", tc.get("name") or "")
        status = "fail" if bad else ("skip" if skipped else "pass")
        # Repeated xdist/teardown records must never erase a failure.
        states = {out.get(node), status}
        out[node] = "fail" if "fail" in states else ("skip" if "skip" in states else "pass")
    return out


def recovered(result, baseline):
    """A whole-module baseline may leave only when every reported test passes."""
    hits = []
    for node in baseline:
        rows = [status for name, status in result.items()
                if name == node or (node.endswith(".py") and name.startswith(node + "::"))]
        if rows and all(status == "pass" for status in rows):
            hits.append(node)
    return sorted(hits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-xml", default="pytest.xml")
    parser.add_argument("--known-xml", default="known.xml")
    parser.add_argument("--baseline", help="Known failures list used by this workflow")
    parser.add_argument("--strict", action="store_true", help="Fail for missing, invalid or empty reports/baseline")
    parser.add_argument("--known-exit-code", help="File containing the report-only pytest exit code")
    args = parser.parse_args(argv)
    baseline_path = args.baseline or ".github/known_failures.txt"
    baseline = None
    errors = []
    if args.baseline or args.strict:
        try:
            baseline = {line.strip() for line in Path(baseline_path).read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.lstrip().startswith("#")}
            if not baseline:
                raise ValueError("baseline contains no test node IDs")
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid baseline {baseline_path}: {exc}")
    if args.known_exit_code:
        try:
            status = int(Path(args.known_exit_code).read_text(encoding="utf-8").strip())
            if status not in (0, 1):
                raise ValueError(f"pytest exit {status}; expected 0 (pass) or 1 (known failures)")
        except (OSError, ValueError) as exc:
            errors.append(f"Incomplete known-failures run: {exc}")

    summary = []
    for title, path, want, level in (
            ("New failures", args.pytest_xml, "fail", "error"),
            (f"Known failures that pass now (remove from {baseline_path})", args.known_xml, "pass", "notice")):
        try:
            result = outcomes(path)
        except (OSError, ET.ParseError) as exc:
            result = None
            errors.append(f"Invalid report {path}: {exc}")
        if not result:
            summary.append(f"### {title}: no report or no test cases\n")
            if args.strict:
                errors.append(f"Missing or empty report: {path}")
            continue
        if args.strict and want == "pass" and baseline is not None:
            missing = sorted(node for node in baseline if not any(
                name == node or (node.endswith(".py") and name.startswith(node + "::"))
                for name in result))
            if missing:
                errors.append(f"Incomplete known-failures report: {len(missing)} baseline entries unobserved (first: {', '.join(missing[:3])})")
        if args.strict and want == "pass" and errors:
            summary.append(f"### {title}: incomplete; no recovery recommendations\n")
            continue
        hits = (recovered(result, baseline) if want == "pass" and baseline is not None
                else sorted(n for n, s in result.items() if s == want))
        summary.append(f"### {title}: {len(hits)}\n")
        if hits:
            summary += ["```", *hits, "```", ""]
            # Keep each annotation below GitHub's 4096-character limit.
            chunk, size, part = [], 0, 1
            for hit in hits + [None]:
                escaped = None if hit is None else hit.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
                if escaped is None or size + len(escaped) > 3500:
                    if chunk:
                        print(f"::{level} title={title} ({len(hits)}) part {part}::" + "%0A".join(chunk))
                        part += 1
                    chunk, size = [], 0
                if escaped is not None:
                    chunk.append(escaped)
                    size += len(escaped) + 3

    for error in errors:
        print("::error::" + error.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))
        summary.append(f"- {error}")
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write("\n".join(summary) + "\n")
    else:
        print("\n".join(summary))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
