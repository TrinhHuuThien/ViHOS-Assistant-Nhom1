
import json
from pathlib import Path
from src.data.processing import load_prepared_csv
from src.baselines.inference import BaselinePredictor
from src.transformer.inference import ViSoBERTPredictor
from src.evaluation.metrics import span_metrics

def main():
    csv_path = Path("data/hard_negatives/challenge_100.csv")
    examples = load_prepared_csv(csv_path)
    print(f"Loaded {len(examples)} examples from {csv_path}")

    # 1. CRF BIO
    base_pred = BaselinePredictor("models/baselines")
    crf_preds = []
    for ex in examples:
        res = base_pred.predict_crf(ex.text)
        pred_chars = set()
        for sp in res["spans"]:
            pred_chars.update(range(sp["start"], sp["end"]))
        crf_preds.append(pred_chars)

    crf_metrics = span_metrics(examples, crf_preds)
    print("\n" + "=" * 50)
    print("=== CRF BIO ON CHALLENGE 100 ===")
    print("=" * 50)
    print(f"Total samples: {crf_metrics['samples']}")
    print(f"Clean samples: {crf_metrics['clean_count']}, HOS samples: {crf_metrics['samples'] - crf_metrics['clean_count']}")
    print(f"False Positives on Clean: {crf_metrics['false_positive_clean']} / {crf_metrics['clean_count']}")
    print(f"False Positive Rate (FPR): {crf_metrics['false_positive_rate']*100:.2f}%")
    print(f"Char Precision: {crf_metrics['char_precision']:.4f}")
    print(f"Char Recall:    {crf_metrics['char_recall']:.4f}")
    print(f"Char F1:        {crf_metrics['char_f1']:.4f}")
    print(f"Exact Match:    {crf_metrics['exact_match']*100:.2f}%")
    print(f"Sentence F1:    {crf_metrics['sentence_f1']:.4f}")
    print(f"Sentence Acc:   {crf_metrics['sentence_accuracy']*100:.2f}%")

    # 2. ViSoBERT Context Final
    visobert_pred = ViSoBERTPredictor("models/visobert_context_final/best", device="cpu")
    bert_preds = []
    for ex in examples:
        res = visobert_pred.predict(ex.text)
        pred_chars = set()
        for sp in res["spans"]:
            pred_chars.update(range(sp["start"], sp["end"]))
        bert_preds.append(pred_chars)

    bert_metrics = span_metrics(examples, bert_preds)
    print("\n" + "=" * 50)
    print("=== ViSoBERT CONTEXT FINAL ON CHALLENGE 100 ===")
    print("=" * 50)
    print(f"Total samples: {bert_metrics['samples']}")
    print(f"False Positives on Clean: {bert_metrics['false_positive_clean']} / {bert_metrics['clean_count']}")
    print(f"False Positive Rate (FPR): {bert_metrics['false_positive_rate']*100:.2f}%")
    print(f"Char Precision: {bert_metrics['char_precision']:.4f}")
    print(f"Char Recall:    {bert_metrics['char_recall']:.4f}")
    print(f"Char F1:        {bert_metrics['char_f1']:.4f}")
    print(f"Exact Match:    {bert_metrics['exact_match']*100:.2f}%")
    print(f"Sentence F1:    {bert_metrics['sentence_f1']:.4f}")
    print(f"Sentence Acc:   {bert_metrics['sentence_accuracy']*100:.2f}%")

    # 3. ViSoBERT Checkpoint Đầu (visobert_hard_negative) để so sánh đối chứng
    if Path("models/visobert_hard_negative/best/config.json").exists():
        bert_init = ViSoBERTPredictor("models/visobert_hard_negative/best", device="cpu")
        init_preds = []
        for ex in examples:
            res = bert_init.predict(ex.text)
            pred_chars = set()
            for sp in res["spans"]:
                pred_chars.update(range(sp["start"], sp["end"]))
            init_preds.append(pred_chars)
        init_metrics = span_metrics(examples, init_preds)
        print("\n" + "=" * 50)
        print("=== ViSoBERT INITIAL CHECKPOINT ON CHALLENGE 100 ===")
        print("=" * 50)
        print(f"False Positives on Clean: {init_metrics['false_positive_clean']} / {init_metrics['clean_count']}")
        print(f"False Positive Rate (FPR): {init_metrics['false_positive_rate']*100:.2f}%")
        print(f"Char F1:        {init_metrics['char_f1']:.4f}")
        print(f"Exact Match:    {init_metrics['exact_match']*100:.2f}%")

if __name__ == "__main__":
    main()
