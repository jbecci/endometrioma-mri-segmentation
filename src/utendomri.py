"""Filename parsing and inventory for UT-EndoMRI."""

import os
import re
from collections import defaultdict

STRUCTURE_WORDS = {
    "ut": "uterus", "uterus": "uterus", "uter": "uterus",
    "ov": "ovary", "ovary": "ovary", "ovaries": "ovary",
    "em": "endometrioma", "endometrioma": "endometrioma", "endo": "endometrioma",
    "cy": "cyst", "cyst": "cyst", "cysts": "cyst",
    "pat": "pat_UNKNOWN",
    "culdesac": "cul_de_sac", "cds": "cul_de_sac", "pod": "cul_de_sac",
    "label": "label", "mask": "mask", "seg": "seg",
}
SEQUENCE_WORDS = {
    "t1": "T1", "t1w": "T1",
    "t2": "T2", "t2w": "T2",
    "t1fs": "T1FS", "t1wfs": "T1FS", "t1fatsat": "T1FS", "t1_fs": "T1FS",
    "t2fs": "T2FS", "t2wfs": "T2FS", "t2fatsat": "T2FS", "t2_fs": "T2FS",
    "fs": "_FS_modifier",
}
RATER_RE = re.compile(r"^r[a-z]*(\d+)$", re.IGNORECASE)

REAL_STRUCTURES = ("uterus", "ovary", "endometrioma", "cyst", "cul_de_sac")

LATERAL_STRUCTURES = ("ovary", "endometrioma")


def norm(tok):
    return re.sub(r"[^a-z0-9]", "", tok.lower())


def find_volumes(root):
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith((".nii", ".nii.gz")):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def parse(path, root):
    rel = os.path.relpath(path, root)
    parts = rel.split(os.sep)
    base = os.path.basename(path)
    stem = base[:-7] if base.endswith(".nii.gz") else base[:-4]

    dataset = next((p for p in parts if p.upper().startswith(("D1", "D2"))),
                   parts[0] if len(parts) > 1 else "?")

    rec = {"rel": rel, "dataset": dataset, "stem": stem, "subject": None,
           "structure": None, "sequence": None, "rater": None, "unknown_tokens": []}

    leftover = []
    for tok in re.split(r"[_\-.]", stem):
        n = norm(tok)
        if not n:
            continue
        m = RATER_RE.match(tok)
        if m:
            rec["rater"] = f"r{int(m.group(1))}"
        elif n in STRUCTURE_WORDS:
            rec["structure"] = STRUCTURE_WORDS[n]
        elif n in SEQUENCE_WORDS:
            rec["sequence"] = SEQUENCE_WORDS[n]
        else:
            leftover.append(tok)

    subj_dir = None
    if len(parts) >= 3 and parts[-2] and parts[-2] != dataset:
        subj_dir = parts[-2]

    rec["subject"] = subj_dir or ("_".join(leftover) if leftover else None)
    if subj_dir and leftover and "_".join(leftover) != subj_dir:
        rec["unknown_tokens"] = [t for t in leftover if t not in subj_dir]

    rec["subject_key"] = f"{dataset}/{rec['subject']}"
    rec["is_label"] = rec["structure"] is not None or rec["rater"] is not None
    return rec


def inventory(root):
    return [parse(p, root) for p in find_volumes(root)]


def rater_groups(recs, min_raters=2):
    """A rater group is one (subject, structure) annotated by >=min_raters raters. Returns {(subject_key, structure): {rater: rel_path}} sorted by key."""
    groups = defaultdict(dict)
    for r in recs:
        if r["structure"] in REAL_STRUCTURES and r["rater"]:
            groups[(r["subject_key"], r["structure"])][r["rater"]] = r["rel"]
    return {k: v for k, v in sorted(groups.items()) if len(v) >= min_raters}
