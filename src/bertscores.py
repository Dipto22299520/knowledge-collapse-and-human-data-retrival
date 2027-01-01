"""BERTScore F1 before the loop and after round 5, both languages. Added on 1 January 2027, after all other scores were known: descriptive only.
BERTScore stays high even when facts are wrong, so never read it alone.

python src/bertscores.py  ->  results/bertscore.csv (one row per model), results/bertscore_diffs.csv
"""
import numpy as np
import pandas as pd

import common as B
import english as E
import side_effects as S

LANG = {"bangla": "bn", "english": "en"}  # the library's own choice: multilingual BERT, layer 9; RoBERTa-large, layer 17
PAIRS = {"bangla": [("mix", "G0"), ("last", "G0"), ("last", "mix")],
         "english": [("main", "G0"), ("mix", "G0"), ("last", "G0"), ("last", "mix"), ("full", "mix"), ("full", "last")]}


def main():
    import torch
    from bert_score import BERTScorer
    rows, diffs = [], []
    for study in S.STUDY:
        _, human = S.texts(study)
        _, f = S.files(study)
        ids, got = sorted(human), {}
        scorer = BERTScorer(lang=LANG[study], device="cuda")
        for arm in dict.fromkeys(a for pair in reversed(PAIRS[study]) for a in reversed(pair)):
            for s in S.SEEDS:
                d = E.read_summaries(f(arm, s, 0 if arm == "G0" else 5))
                assert set(d) == set(human), (study, arm, s)
                full = [i for i in ids if d[i].strip()]  # an empty output scores 0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    x = scorer.score([d[i] for i in full], [human[i] for i in full], batch_size=128)[2].float().cpu().numpy()
                got[arm, s] = pd.Series(x, index=full, dtype=float).reindex(ids, fill_value=0.0)
                rows.append({"study": study, "arm": arm, "round": 0 if arm == "G0" else 5, "seed": s, "bertscore": 100 * got[arm, s].mean(), "empty": len(ids) - len(full)})
                print(f"{study} {arm} seed {s}: {rows[-1]['bertscore']:.2f}", flush=True)
        for a, b in PAIRS[study]:
            d = [got[a, s] - got[b, s] for s in S.SEEDS]
            for s, x in zip([*S.SEEDS, "all"], [*d, pd.concat(d, axis=1).mean(axis=1)]):
                u, lo, hi = E.interval(x)
                diffs.append({"study": study, "a": a, "b": b, "seed": s, "diff": 100 * u, "lo": 100 * lo, "hi": 100 * hi})
        del scorer
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(B.p("results", "bertscore.csv"), index=False)
    pd.DataFrame(diffs).to_csv(B.p("results", "bertscore_diffs.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["study", "arm"], sort=False).bertscore.mean().round(2).to_string())
    print(pd.DataFrame(diffs).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
