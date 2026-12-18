"""Preprocessing, training, evaluation, and model export for Kredivo BiLSTM sentiment analysis."""

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from sentiment_core import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    BiLSTMClassifier,
    SentimentPredictor,
    build_vocab,
    encode_text,
    preprocess_text,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LEN = 64
EMBED_DIM = 96
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.35
BATCH_SIZE = 32
EPOCHS = 18
LR = 1.5e-3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(4)

    raw_path = DATA_DIR / "dataset_kredivo_raw.csv"
    df = pd.read_csv(raw_path)
    raw_shape = list(df.shape)
    raw_rating_counts = {str(k): int(v) for k, v in df["rating"].value_counts().items()}

    # 1. Labeling: rating 5 -> positive, rating 1 -> negative
    df = df[df["rating"].isin([1, 5])].copy()
    df["label"] = df["rating"].map({5: "positive", 1: "negative"})
    df["label_id"] = df["label"].map(LABEL_TO_ID)

    # 2. Preprocessing text & removing empty / duplicate clean texts (avoid train/test leakage)
    df["clean_text"] = df["komentar"].astype(str).map(preprocess_text)
    df = df[df["clean_text"].str.len() > 0].copy()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
    after_dedup = len(df)

    labeled_cols = [
        "review_id",
        "dari_siapa",
        "rating",
        "label",
        "komentar",
        "clean_text",
        "tanggal",
        "thumbs_up",
    ]
    labeled_path = DATA_DIR / "dataset_kredivo_labeled.csv"
    df[labeled_cols].to_csv(labeled_path, index=False)

    clean_counts = {str(k): int(v) for k, v in df["label"].value_counts().items()}

    # Plot label distribution
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=130)
    counts = [clean_counts.get("negative", 0), clean_counts.get("positive", 0)]
    bars = ax.bar(["Negative (Bintang 1)", "Positive (Bintang 5)"], counts, color=["#DC2626", "#16A34A"])
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Jumlah Ulasan")
    ax.set_title("Distribusi Kelas Dataset Kredivo Bersih", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "class_distribution.png")
    plt.close(fig)

    # 3. Stratified split: 75% train, 10% validation, 15% test
    train_df, temp_df = train_test_split(
        df, test_size=0.25, stratify=df["label_id"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.60, stratify=temp_df["label_id"], random_state=SEED
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 4. Vocabulary & sequence encoding (fit ONLY on training data)
    vocab = build_vocab(train_df["clean_text"].tolist(), min_freq=2, max_vocab=6000)

    def to_loader(sub_df: pd.DataFrame, shuffle: bool) -> DataLoader:
        x_arr = np.array([encode_text(t, vocab, MAX_LEN) for t in sub_df["clean_text"]], dtype=np.int64)
        y_arr = sub_df["label_id"].to_numpy(dtype=np.int64)
        ds = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(y_arr))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = to_loader(train_df, shuffle=True)
    val_loader = to_loader(val_df, shuffle=False)
    test_loader = to_loader(test_df, shuffle=False)

    # Handle slight post-dedup class imbalance with inverse-frequency class weights
    cls_counts = train_df["label_id"].value_counts().sort_index().to_numpy()
    cls_weights = len(train_df) / (2.0 * cls_counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float32))

    # 5. Model setup & training loop
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        num_classes=2,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss, tr_preds, tr_targets = 0.0, [], []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_preds.extend(logits.argmax(dim=-1).tolist())
            tr_targets.extend(yb.tolist())

        tr_loss /= len(train_df)
        tr_acc = accuracy_score(tr_targets, tr_preds)

        model.eval()
        va_loss, va_preds, va_targets = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += loss.item() * len(yb)
                va_preds.extend(logits.argmax(dim=-1).tolist())
                va_targets.extend(yb.tolist())

        va_loss /= len(val_df)
        va_acc = accuracy_score(va_targets, va_preds)
        va_f1 = f1_score(va_targets, va_preds, average="macro")
        scheduler.step(va_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} acc={va_acc:.4f} macro_f1={va_f1:.4f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # Save trained artifacts
    config = {
        "architecture": "Bidirectional LSTM (2-layer + Masked Mean/Max Pooling)",
        "vocab_size": len(vocab),
        "max_len": MAX_LEN,
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "best_epoch": best_epoch,
        "seed": SEED,
    }
    torch.save(model.state_dict(), MODEL_DIR / "bilstm_sentiment.pt")
    (MODEL_DIR / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    (MODEL_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # 6. Final evaluation on held-out test set
    te_preds, te_probs, te_targets = [], [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1).numpy()
            te_probs.extend(probs.tolist())
            te_preds.extend(probs.argmax(axis=-1).tolist())
            te_targets.extend(yb.tolist())

    cm = confusion_matrix(te_targets, te_preds, labels=[0, 1])
    acc = accuracy_score(te_targets, te_preds)
    prec_macro = precision_score(te_targets, te_preds, average="macro", zero_division=0)
    rec_macro = recall_score(te_targets, te_preds, average="macro", zero_division=0)
    f1_macro = f1_score(te_targets, te_preds, average="macro", zero_division=0)
    prec_pos = precision_score(te_targets, te_preds, pos_label=1, zero_division=0)
    rec_pos = recall_score(te_targets, te_preds, pos_label=1, zero_division=0)
    f1_pos = f1_score(te_targets, te_preds, pos_label=1, zero_division=0)
    prec_neg = precision_score(te_targets, te_preds, pos_label=0, zero_division=0)
    rec_neg = recall_score(te_targets, te_preds, pos_label=0, zero_division=0)
    f1_neg = f1_score(te_targets, te_preds, pos_label=0, zero_division=0)
    report_str = classification_report(
        te_targets, te_preds, target_names=["negative", "positive"], digits=4
    )
    print("\n=== TEST SET CLASSIFICATION REPORT ===")
    print(report_str)
    print("Confusion Matrix (rows=actual [neg, pos], cols=pred [neg, pos]):\n", cm)

    # Save test predictions CSV
    test_out = test_df[["rating", "label", "komentar", "clean_text"]].copy()
    test_out["pred_label"] = [ID_TO_LABEL[i] for i in te_preds]
    test_out["prob_negative"] = [round(p[0], 4) for p in te_probs]
    test_out["prob_positive"] = [round(p[1], 4) for p in te_probs]
    test_out["benar"] = test_out["label"] == test_out["pred_label"]
    test_out.to_csv(MODEL_DIR / "test_predictions.csv", index=False)

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=140)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Prediksi Negative", "Prediksi Positive"],
        yticklabels=["Aktual Negative", "Aktual Positive"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix Test Set BiLSTM (Acc: {acc*100:.2f}%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "confusion_matrix.png")
    plt.close(fig)

    # Plot Training Curve
    ep_range = range(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=140)
    ax1.plot(ep_range, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    ax1.plot(ep_range, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Loss Training vs Validasi")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(ep_range, history["train_acc"], label="Train Accuracy", marker="o", markersize=3)
    ax2.plot(ep_range, history["val_acc"], label="Val Accuracy", marker="s", markersize=3)
    ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Accuracy Training vs Validasi")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "training_curve.png")
    plt.close(fig)

    # 7. Predict brand-new unseen Indonesian review sentences using saved predictor
    predictor = SentimentPredictor(MODEL_DIR)
    sample_inputs = [
        ("Aplikasi sangat membantu, proses pencairan cepat dan mudah digunakan.", "positive"),
        ("Mantap sekali Kredivo, limit besar dan cicilan lancar tanpa kendala.", "positive"),
        ("Parah aplikasi sering error, bunga mencekik dan pencairan dipersulit!", "negative"),
        ("Kecewa banget limit tiba tiba diblokir padahal tidak pernah telat bayar.", "negative"),
        ("Aplikasi tidak bagus, pelayanan lambat dan susah login setelah update.", "negative"),
        ("Terima kasih Kredivo sangat bermanfaat di saat darurat.", "positive"),
    ]
    sample_results = []
    print("\n=== PREDIKSI DATA TEKS BARU ===")
    for txt, expected in sample_inputs:
        out = predictor.predict(txt)
        out["expected"] = expected
        sample_results.append(out)
        print(f"- [{out['label'].upper()} {out['confidence']*100:.2f}% | exp={expected}] {txt}")

    metrics = {
        "dataset": {
            "raw_shape": raw_shape,
            "raw_rating_counts": raw_rating_counts,
            "after_empty_removal": before_dedup,
            "after_deduplication": after_dedup,
            "clean_class_counts": clean_counts,
            "split": {
                "train": int(len(train_df)),
                "val": int(len(val_df)),
                "test": int(len(test_df)),
            },
        },
        "test_metrics": {
            "accuracy": round(float(acc), 6),
            "precision_macro": round(float(prec_macro), 6),
            "recall_macro": round(float(rec_macro), 6),
            "f1_macro": round(float(f1_macro), 6),
            "precision_positive": round(float(prec_pos), 6),
            "recall_positive": round(float(rec_pos), 6),
            "f1_positive": round(float(f1_pos), 6),
            "precision_negative": round(float(prec_neg), 6),
            "recall_negative": round(float(rec_neg), 6),
            "f1_negative": round(float(f1_neg), 6),
            "confusion_matrix": cm.tolist(),
        },
        "history": history,
        "classification_report": report_str,
        "sample_predictions": sample_results,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nSemua artefak model & metrik berhasil disimpan di:", MODEL_DIR)


if __name__ == "__main__":
    main()
