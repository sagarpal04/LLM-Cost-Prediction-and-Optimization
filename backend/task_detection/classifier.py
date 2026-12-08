import re
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def _norm(s):
    return re.sub(r"\d+", "#", s.lower())


def assign_tasks(df, min_sim=0.25, k=6):
    out = df.copy()
    out["task_source"] = "tag"
    tagged = out.task_tag.notna().values
    missing = ~tagged
    if not missing.any():
        return out
    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(out.prompt.map(_norm))
    mi = np.where(missing)[0]
    if tagged.any():
        tasks, cents = [], []
        for t in out.loc[tagged, "task_tag"].unique():
            idx = np.where(tagged & (out.task_tag == t).values)[0]
            c = np.asarray(X[idx].mean(axis=0))
            cents.append(c / (np.linalg.norm(c) + 1e-12)); tasks.append(t)
        sims = np.asarray(X[mi] @ np.vstack(cents).T)
        best, score = sims.argmax(1), sims.max(1)
        out.loc[mi, "task_tag"] = [tasks[b] if s >= min_sim else "unknown" for b, s in zip(best, score)]
        out.loc[mi, "task_source"] = "similarity"
    else:
        km = KMeans(min(k, len(mi)), n_init=10, random_state=0).fit(X[mi])
        out.loc[mi, "task_tag"] = [f"cluster_{c}" for c in km.labels_]
        out.loc[mi, "task_source"] = "clustering"
    return out
