from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dataset_path = base_dir / "data" / "SMSSpamCollection"
    output_dir = base_dir / "modele"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_path}")

    print("1. Chargement du dataset SMSSpamCollection...")
    df = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
    )
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()

    # Conversion des labels : spam -> 1, ham -> 0
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)

    print(f"   Total messages : {len(df)} | Ham : {(df['target'] == 0).sum()} | Spam : {(df['target'] == 1).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    print("2. Entraînement du pipeline TF-IDF + MultinomialNB...")
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=10000,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.5)),
        ]
    )

    pipeline.fit(X_train, y_train)

    print("3. Évaluation sur le jeu de test...")
    y_pred = pipeline.predict(X_test)
    print("\n--- Rapport de classification (0 = ham, 1 = spam) ---")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4))

    cm = confusion_matrix(y_test, y_pred)
    print("--- Matrice de confusion ---")
    print(cm)

    model_path = output_dir / "spam_classifier.joblib"
    joblib.dump(pipeline, model_path)
    print(f"\n4. Modèle sauvegardé avec succès dans : {model_path}")

    # Test rapide de prédiction
    samples = [
        "URGENT! You have won a $1000 cash prize. Call now to claim!",
        "Hey, are we still meeting at 3 PM for the project?",
    ]
    preds = pipeline.predict(samples)
    probs = pipeline.predict_proba(samples)
    print("\n--- Test rapide ---")
    for text, pred, prob in zip(samples, preds, probs):
        label_str = "SPAM" if pred == 1 else "HAM"
        print(f"[{label_str} | proba_spam={prob[1]:.4f}] {text}")


if __name__ == "__main__":
    main()