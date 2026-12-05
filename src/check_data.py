#!/usr/bin/env python3
"""
Audit the UT-EndoMRI archive: files, sequences, raters and image-mask alignment.

    python src/check_data.py --root UT-EndoMRI
"""

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict

try:
    import numpy as np
    import nibabel as nib
except ImportError as e:
    sys.exit(f"Missing dependency: {e}. Install with:  pip install numpy nibabel")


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

BAR = "=" * 78
SUB = "-" * 78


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
    """Best-effort parse. Returns a dict; unknown tokens are preserved for reporting."""
    rel = os.path.relpath(path, root)
    parts = rel.split(os.sep)
    base = os.path.basename(path)
    stem = base[:-7] if base.endswith(".nii.gz") else base[:-4]

    dataset = next((p for p in parts if p.upper().startswith(("D1", "D2"))), parts[0] if len(parts) > 1 else "?")

    tokens = re.split(r"[_\-.]", stem)
    rec = {
        "rel": rel, "dataset": dataset, "stem": stem,
        "subject": None, "structure": None, "sequence": None,
        "rater": None, "unknown_tokens": [],
    }

    leftover = []
    for tok in tokens:
        n = norm(tok)
        if not n:
            continue
        if RATER_RE.match(tok):
            rec["rater"] = f"r{int(RATER_RE.match(tok).group(1))}"
        elif n in STRUCTURE_WORDS:
            rec["structure"] = STRUCTURE_WORDS[n]
        elif n in SEQUENCE_WORDS:
            rec["sequence"] = SEQUENCE_WORDS[n]
        else:
            leftover.append(tok)

    subj_dir = None
    if len(parts) >= 3:
        cand = parts[-2]
        if cand and cand != dataset:
            subj_dir = cand

    rec["subject"] = subj_dir or ("_".join(leftover) if leftover else None)
    if subj_dir and leftover and "_".join(leftover) != subj_dir:
        rec["unknown_tokens"] = [t for t in leftover if t not in subj_dir]

    rec["subject_key"] = f"{dataset}/{rec['subject']}"
    rec["is_label"] = rec["structure"] is not None or rec["rater"] is not None
    return rec


def header(n, title):
    print(f"\n{BAR}\n  {n}. {title}\n{BAR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Extracted UT-EndoMRI directory")
    ap.add_argument("--quick", action="store_true", help="Skip loading mask voxel data")
    ap.add_argument("--outdir", default=None, help="Where to write CSVs (default: alongside this script)")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    if not os.path.isdir(root):
        sys.exit(f"Not a directory: {root}")
    outdir = os.path.abspath(args.outdir) if args.outdir else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(outdir, exist_ok=True)

    print(f"\nRoot: {root}")
    vols = find_volumes(root)
    print(f"Found {len(vols)} NIfTI files.")
    if not vols:
        sys.exit("No .nii/.nii.gz found. Is the archive extracted?")

    recs = [parse(p, root) for p in vols]

    header(0, "RAW SAMPLE")
    print("The parser below is a guess. Check these against it:\n")
    for r in recs[:12]:
        print("   ", r["rel"])
    if len(recs) > 12:
        print(f"    ... and {len(recs) - 12} more")

    unknown = Counter(t for r in recs for t in r["unknown_tokens"])
    if unknown:
        print("\n  Tokens the parser did not recognise:")
        for tok, n in unknown.most_common(25):
            print(f"      {tok!r:24} x{n}")

    header(1, "SEQUENCE INVENTORY")
    by_ds_seq = defaultdict(Counter)
    subj_seqs = defaultdict(set)
    for r in recs:
        if not r["is_label"] and r["sequence"]:
            by_ds_seq[r["dataset"]][r["sequence"]] += 1
            subj_seqs[r["subject_key"]].add(r["sequence"])
    for ds in sorted(by_ds_seq):
        print(f"\n  {ds}:")
        for seq, n in sorted(by_ds_seq[ds].items()):
            print(f"      {seq:10} {n:5} files")

    print("\n  Per-subject sequence completeness:")
    combos = defaultdict(Counter)
    for sk, seqs in subj_seqs.items():
        combos[sk.split("/")[0]]["+".join(sorted(seqs)) or "(none)"] += 1
    for ds in sorted(combos):
        print(f"\n  {ds}:")
        for combo, n in combos[ds].most_common():
            print(f"      {n:4} subjects: {combo}")

    header(2, "RATER COVERAGE")
    struct_rater = defaultdict(lambda: defaultdict(set))
    for r in recs:
        if r["structure"]:
            struct_rater[r["structure"]][r["subject_key"]].add(r["rater"] or "unlabelled")

    print(f"\n  {'structure':<16}{'subjects':>10}{'>=2 raters':>12}{'>=3 raters':>12}")
    print("  " + SUB[:52])
    rater_counts = {}
    for st in sorted(struct_rater):
        subs = struct_rater[st]
        real = {s: {x for x in rs if x != "unlabelled"} for s, rs in subs.items()}
        ge2 = sum(1 for rs in real.values() if len(rs) >= 2)
        ge3 = sum(1 for rs in real.values() if len(rs) >= 3)
        rater_counts[st] = (len(subs), ge2, ge3)
        print(f"  {st:<16}{len(subs):>10}{ge2:>12}{ge3:>12}")

    header(3, "REGISTRATION CHECK")
    print("  Comparing affine / shape / spacing across sequences within each subject.\n")
    subj_imgs = defaultdict(list)
    for r in recs:
        if not r["is_label"] and r["sequence"]:
            subj_imgs[r["subject_key"]].append(r)

    checked = aligned = shape_mismatch = affine_mismatch = 0
    examples = []
    for sk, items in sorted(subj_imgs.items()):
        if len(items) < 2:
            continue
        checked += 1
        metas = []
        for it in items:
            try:
                img = nib.load(os.path.join(root, it["rel"]))
                metas.append((it["sequence"], tuple(img.shape[:3]), np.asarray(img.affine, dtype=float)))
            except Exception as e:
                examples.append(f"    ! could not read {it['rel']}: {e}")
        if len(metas) < 2:
            continue
        shapes = {m[1] for m in metas}
        max_aff = max(float(np.abs(metas[0][2] - m[2]).max()) for m in metas[1:])
        if len(shapes) > 1:
            shape_mismatch += 1
            if len(examples) < 8:
                examples.append(f"    {sk}: shapes differ {sorted(shapes)}")
        elif max_aff > 1e-3:
            affine_mismatch += 1
            if len(examples) < 8:
                examples.append(f"    {sk}: shapes match but affine differs by {max_aff:.3f}")
        else:
            aligned += 1

    print(f"    subjects with >=2 sequences : {checked}")
    print(f"    fully aligned               : {aligned}")
    print(f"    shape mismatch              : {shape_mismatch}")
    print(f"    same shape, affine differs  : {affine_mismatch}")
    if examples:
        print("\n  Examples:")
        for e in examples:
            print(e)

    if checked and aligned == checked:
        print("\n  Sequences appear co-registered.")
    elif checked:
        print("\n  Sequences are not uniformly aligned.")
    else:
        print("\n  No subject had 2+ parseable sequences.")

    header(4, "VOXEL SPACING")
    spac = Counter()
    for items in list(subj_imgs.values())[:60]:
        for it in items[:1]:
            try:
                z = nib.load(os.path.join(root, it["rel"])).header.get_zooms()[:3]
                spac[tuple(round(float(v), 2) for v in z)] += 1
            except Exception:
                pass
    for s, n in spac.most_common(12):
        ratio = (s[2] / min(s[0], s[1])) if min(s[0], s[1]) else float("nan")
        flag = "  <-- highly anisotropic, prefer 2.5D" if ratio >= 3 else ""
        print(f"    {str(s):28} x{n:<4} through/in-plane ratio {ratio:.1f}{flag}")

    if not args.quick:
        header(5, "MASK CONTENT")
        print("  Loading mask voxels. Use --quick to skip.\n")
        nonempty = Counter()
        total = Counter()
        labelvals = defaultdict(Counter)
        for r in recs:
            if not r["structure"]:
                continue
            try:
                d = np.asanyarray(nib.load(os.path.join(root, r["rel"])).dataobj)
            except Exception:
                continue
            total[r["structure"]] += 1
            vals = np.unique(d)
            vals = vals[vals != 0]
            if vals.size:
                nonempty[r["structure"]] += 1
                for v in vals[:8]:
                    labelvals[r["structure"]][float(v)] += 1

        print(f"  {'structure':<16}{'files':>8}{'non-empty':>12}{'distinct non-zero values seen':>34}")
        print("  " + SUB[:70])
        for st in sorted(total):
            vals = ",".join(str(v) for v, _ in sorted(labelvals[st].items())[:6])
            print(f"  {st:<16}{total[st]:>8}{nonempty[st]:>12}{vals:>34}")
        print("\n  Values {1,2} mean left/right are separate labels.")

    inv = os.path.join(outdir, "inventory.csv")
    with open(inv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rel", "dataset", "subject", "subject_key",
                                          "sequence", "structure", "rater", "is_label"])
        w.writeheader()
        for r in recs:
            w.writerow({k: r[k] for k in w.fieldnames})

    header(6, "SUMMARY")
    for st in sorted(rater_counts):
        n_all, n2, n3 = rater_counts[st]
        print(f"  {st}: {n_all} subjects | {n2} with >=2 raters | {n3} with >=3 raters")
    print(f"\n  Inventory written to: {inv}")
    print()


if __name__ == "__main__":
    main()
