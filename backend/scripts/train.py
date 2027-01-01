from app.pipeline import train_and_register

for r in train_and_register():
    print(r["model"], r["vectorizer"], {k: r["metrics"][k] for k in ("accuracy", "f1", "mcc", "brier")})
