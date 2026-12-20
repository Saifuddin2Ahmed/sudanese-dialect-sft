# Sudanese Dialect SFT (SDN-based)

A small instruction-tuning set in **Sudanese Arabic**, built from the transcripts of the
Sudanese dialect speech dataset by Ayman Mansour (SDN), for training and evaluating
language models that should answer in Sudanese Arabic. Prepared by Birtal Lab for the
AMIYA 2027 shared task (VarDial @ EACL 2027) and offered to all participating teams.

| Split | Rows | Source utterances | Speakers |
|---|---|---|---|
| train | 5,341 | 3,064 | 19 |
| dev | 450 | 302 | 15 (disjoint from train) |

No target sentence is shared between train and dev. The split is speaker-disjoint.

## Format

One JSON object per line (`data/train.jsonl`, `data/dev.jsonl`):

```json
{"task": "reply", "clip_ids": ["hm_05_0027", "hm_05_0028"],
 "messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}],
 "split": "train", "source": "SDN (...)", "licence": "CC-BY-4.0"}
```

Tasks:
- `reply`: the next turn of the same recording as the answer to the previous turn (2,422 train rows).
- `continue`: continue a Sudanese sentence (1,571).
- `speak`: write a Sudanese sentence that uses a given word (1,348).

Instructions are mixed Sudanese, Modern Standard Arabic and English; the system prompt is
varied or absent. Templates are our own. Rows were filtered for very short lines, non-Arabic
text, phone numbers, e-mails, URLs and a small abuse list. `data/stats.json` has the counts.
`build_sdn_instructions.py` is the script that built the set (seed 13).

## Limitations

The transcripts come from TV drama and comedy speech, so the set teaches dialect form and
everyday register, not long helpful answers. Some `reply` pairs cross a scene cut and are not
coherent. Mix it with general instruction data.

## Licence and attribution

CC BY 4.0, the same licence as the source corpus. Please cite the source dataset:

> Ayman Mansour. Sudanese dialect speech dataset, version 1.1.
> Zenodo, 2022. doi:10.5281/zenodo.6869079

and this set:

> Saifuddin Ahmed. Sudanese Dialect SFT (SDN-based). Birtal Lab, 2026.
> https://github.com/Saifuddin2Ahmed/sudanese-dialect-sft
