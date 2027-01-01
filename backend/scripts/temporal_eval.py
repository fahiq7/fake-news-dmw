"""Train on older articles, test on newer ones. Does not touch the deployed models."""
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from app.config import ARTIFACT_DIR, DATA_DIR, RANDOM_STATE, TRAIN_TEXT_CHARS
from app.features import build_vectorizer
from app.models import _fit_classifier, evaluate
from app.preprocessing import clean_text

frames = []
for name, label in (("Fake.csv", 1), ("True.csv", 0)):
    d = pd.read_csv(DATA_DIR / "raw" / name)
    d["label"] = label
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="mixed", errors="coerce")
df["text"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str[:TRAIN_TEXT_CHARS]
total = len(df)
df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("text")
# keep only the period covered by BOTH classes, so date alone cannot reveal the label
span = df.groupby("label")["date"].agg(["min", "max"])
df = df[df["date"].between(span["min"].max(), span["max"].min())]
df["clean"] = df["text"].map(clean_text)
df = df[df["clean"] != ""]

cut = df["date"].quantile(0.8)
old, new = df[df["date"] <= cut], df[df["date"] > cut]
rnd_tr, rnd_te = train_test_split(df, test_size=len(new), stratify=df["label"], random_state=RANDOM_STATE)
out = {"rows_raw": total, "rows_used": len(df), "cutoff": str(cut.date()), "splits": {}}
for split, (tr, te) in {"random": (rnd_tr, rnd_te), "temporal": (old, new)}.items():
    res = out["splits"][split] = {"n_train": len(tr), "n_test": len(te),
        "fake_share_train": round(float(tr.label.mean()), 3), "fake_share_test": round(float(te.label.mean()), 3), "models": {}}
    for v in ("tfidf", "bow"):
        vec = build_vectorizer(v)
        A, B = vec.fit_transform(tr["clean"]), vec.transform(te["clean"])
        for a in ("naive_bayes", "svm"):
            clf, _ = _fit_classifier(a, A, tr["label"])
            m = evaluate(te["label"], clf.predict(B))
            m["fpr"] = round(m["fp"] / max(m["fp"] + m["tn"], 1), 4)
            m["fnr"] = round(m["fn"] / max(m["fn"] + m["tp"], 1), 4)
            res["models"][f"{a}/{v}"] = m
    print(split, {k: res[k] for k in res if k != "models"})
    for k, m in res["models"].items():
        print(k, m["accuracy"], m["f1"], m["fpr"], m["fnr"])
print(out["rows_raw"], out["rows_used"], out["cutoff"])
(ARTIFACT_DIR / "temporal_metrics.json").write_text(json.dumps(out, indent=2))
