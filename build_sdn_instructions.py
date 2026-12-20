"""Build a small Sudanese-Arabic chat SFT set from the SDN speech-corpus transcripts.

Source: "Sudanese dialect speech dataset", Ayman Mansour (supervised by Wafaa F. Mukhtar),
Zenodo doi:10.5281/zenodo.6869079 (v1.1), CC BY 4.0. Only the .txt transcripts are read;
no audio is used or redistributed.

Speaker split: the speaker-disjoint split of sudanese-asr-eval (splits/sdn_split_v1.tsv).
Its `dev` speakers become our dev set; its `train` and `test` speakers become our train set
(the ASR test split has no role in AMIYA, which never evaluates on SDN).

Tasks (all templates written by us; no AL-QASIDA / Palm / FLORES / MADAR text is used):
  reply     : previous utterance of the same recording -> next utterance (dialogue turn)
  continue  : first part of an utterance -> the rest
  speak     : "say something about <topic word> in Sudanese" style open prompt -> utterance
Instruction languages are mixed (Sudanese, MSA, English) because the AMIYA evaluation uses
monolingual DA prompts, English prompts asking for DA output, and translation prompts.

Usage (run with -I; the zip is untrusted input):
  python -I build_sdn_instructions.py --zip <Sudanese_dialect_speech_dataset.zip>
      --split <sudanese-asr-eval>/splits/sdn_split_v1.tsv --out <dir> [--seed 13]
Writes <out>/sdn_sft_train.jsonl, <out>/sdn_sft_dev.jsonl, <out>/sdn_sft_stats.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict

SDN_MD5 = "61effea8ff14daa690bb0e05f9930719"
SDN_FILES = "SDN Dialect Corpus v1.0/Dataset files/"
SOURCE = "SDN (Mansour & Mukhtar, Zenodo 10.5281/zenodo.6869079 v1.1, CC BY 4.0)"

SYSTEM_PROMPTS = [
    "أنت سوداني. اتكلم باللهجة السودانية بس.",
    "You are a Sudanese assistant. Always answer in Sudanese Arabic.",
    "أنت مساعد سوداني، رد دايماً باللهجة السودانية.",
    None,  # no system prompt: the model must still answer in Sudanese
]

REPLY_TEMPLATES = [
    "رد على الكلام دا باللهجة السودانية: {x}",
    "واحد قال ليك: «{x}». حترد عليه كيف بالسوداني؟",
    "رد على هذا الكلام باللهجة السودانية: {x}",
    "Reply to this in Sudanese Arabic: {x}",
    "Someone told you: \"{x}\". Answer them in Sudanese Arabic.",
    "{x}",  # plain conversational turn
]
CONTINUE_TEMPLATES = [
    "كمّل الكلام دا باللهجة السودانية: {x}",
    "أكمل الجملة التالية باللهجة السودانية: {x}",
    "Continue this sentence in Sudanese Arabic: {x}",
    "Complete the following in Sudanese Arabic: {x}",
]
SPEAK_TEMPLATES = [
    "قول جملة بالسوداني فيها كلمة «{x}».",
    "اكتب جملة باللهجة السودانية تستخدم فيها كلمة «{x}».",
    "Write one sentence in Sudanese Arabic that uses the word \"{x}\".",
]

BIDI = re.compile("[‎‏‪-‮⁦-⁩﻿]")
ARABIC = re.compile("[ء-ي]")
PII = re.compile(r"(\d[\d\s\-]{6,}\d)|(@\w)|(https?://)|(\S+@\S+\.\w+)")
# Minimal abuse filter (Sudanese/MSA insults); rows containing these are dropped.
ABUSE = {"حمار", "كلب", "ابن الكلب", "زبالة", "حيوان", "وسخ", "قحبة", "شرموط", "عرص"}
WORD = re.compile(r"[ء-ي]{4,}")
STOP = {"والله", "عشان", "كمان", "يعني", "انتو", "إنتو", "ياخي", "الزول", "هسي", "كدا", "ساكت",
        "بتاع", "بتاعة", "عندنا", "عندهم", "بالجد", "برضو", "هسع", "لكين", "ولكن", "الناس"}


def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = BIDI.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def ok(s: str) -> bool:
    if len(s.split()) < 3 or len(s) > 600:
        return False
    if len(ARABIC.findall(s)) < 0.6 * len(re.sub(r"\W", "", s) or "x"):
        return False
    if PII.search(s):
        return False
    return not any(w in s for w in ABUSE)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_split(path: str):
    lines = [l for l in open(path, encoding="utf-8") if not l.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def clip_key(cid: str):
    """'hm_02_0072' -> ('hm_02', 72): recording + position, for ordering turns."""
    m = re.match(r"^(.*)_(\d+)$", cid)
    return (m.group(1), int(m.group(2))) if m else (cid, 0)


def chat(rng, user: str, assistant: str):
    sp = rng.choice(SYSTEM_PROMPTS)
    msgs = ([{"role": "system", "content": sp}] if sp else [])
    return msgs + [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def build(utts, rng, split):
    """utts: list of dict(id, text, speaker, program). Returns list of SFT rows."""
    rows = []
    by_rec = defaultdict(list)
    for u in utts:
        by_rec[clip_key(u["id"])[0]].append(u)
    for rec, us in by_rec.items():
        us.sort(key=lambda u: clip_key(u["id"])[1])
        for a, b in zip(us, us[1:]):
            # adjacent clip numbers in one recording = consecutive turns
            if clip_key(b["id"])[1] - clip_key(a["id"])[1] > 2:
                continue
            if ok(a["text"]) and ok(b["text"]):
                t = rng.choice(REPLY_TEMPLATES)
                rows.append(dict(task="reply", clip_ids=[a["id"], b["id"]],
                                 messages=chat(rng, t.format(x=a["text"]), b["text"])))
    for u in utts:
        s = u["text"]
        if not ok(s):
            continue
        w = s.split()
        if len(w) >= 8:
            cut = rng.randint(max(3, len(w) // 3), len(w) - 3)
            t = rng.choice(CONTINUE_TEMPLATES)
            rows.append(dict(task="continue", clip_ids=[u["id"]],
                             messages=chat(rng, t.format(x=" ".join(w[:cut]) + " ..."), " ".join(w[cut:]))))
        cands = [x for x in WORD.findall(s) if x not in STOP]
        if cands and rng.random() < 0.5:
            t = rng.choice(SPEAK_TEMPLATES)
            rows.append(dict(task="speak", clip_ids=[u["id"]],
                             messages=chat(rng, t.format(x=rng.choice(cands)), s)))
    for r in rows:
        r.update(split=split, source=SOURCE, licence="CC-BY-4.0")
    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N clips")
    ap.add_argument("--skip-md5", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if not a.skip_md5:
        got = md5(a.zip)
        if got != SDN_MD5:
            sys.exit(f"md5 mismatch: {got} != {SDN_MD5}")
    rows = read_split(a.split)
    if a.limit:
        rows = rows[: a.limit]
    z = zipfile.ZipFile(a.zip)
    names = set(z.namelist())
    utts = {"train": [], "dev": []}
    missing = 0
    for r in rows:
        name = SDN_FILES + r["id"] + ".txt"
        if name not in names:
            missing += 1
            continue
        text = clean(z.read(name).decode("utf-8-sig"))
        dst = "dev" if r["split"] == "dev" else "train"
        utts[dst].append(dict(id=r["id"], text=text, speaker=r["speaker"], program=r.get("program", "")))

    rng = random.Random(a.seed)
    import os
    os.makedirs(a.out, exist_ok=True)
    stats = {"source": SOURCE, "seed": a.seed, "missing_txt": missing, "zip_md5_checked": not a.skip_md5}
    train_targets = set()
    for split in ("train", "dev"):
        out = build(utts[split], rng, split)
        # drop exact duplicates; dev also drops any target sentence that occurs in train
        seen, dedup = set(), []
        for r in out:
            k = (r["messages"][-2]["content"], r["messages"][-1]["content"])
            if k in seen or (split == "dev" and k[1] in train_targets):
                continue
            seen.add(k)
            dedup.append(r)
        if split == "train":
            train_targets = {r["messages"][-1]["content"] for r in dedup}
        with open(os.path.join(a.out, f"sdn_sft_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in dedup:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {"utterances": len(utts[split]), "rows": len(dedup),
                        "by_task": dict(Counter(r["task"] for r in dedup)),
                        "speakers": sorted({u["speaker"] for u in utts[split]}, key=lambda x: int(x) if x.isdigit() else 0)}
    # train/dev must not share a target sentence
    tr = {json.loads(l)["messages"][-1]["content"] for l in open(os.path.join(a.out, "sdn_sft_train.jsonl"), encoding="utf-8")}
    dv = {json.loads(l)["messages"][-1]["content"] for l in open(os.path.join(a.out, "sdn_sft_dev.jsonl"), encoding="utf-8")}
    stats["shared_targets_train_dev"] = len(tr & dv)
    with open(os.path.join(a.out, "sdn_sft_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
