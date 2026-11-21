from __future__ import annotations

import argparse
from pathlib import Path

from src.common.io import load_json, save_json
from src.baselines.tfidf import EXPERIMENT_CONFIGS, train_tfidf
from src.evaluation.build_comparison import build_comparison


def generate_summary(results: dict[str, object], output_md: Path | None = None) -> str:
    rows = []
    # Header
    header = (
        "| STT | Mô hình | Bộ phân lớp | Tiền xử lý | Dev F1 (C) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |"
    )
    divider = (
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    )
    rows.extend([header, divider])

    # Sắp xếp theo Test F1 giảm dần
    sorted_items = sorted(
        results.items(),
        key=lambda item: float(item[1]["test"]["f1"]),
        reverse=True,
    )

    best_key = sorted_items[0][0]
    best_auc_key = max(results, key=lambda key: results[key]["test"]["roc_auc"])
    best_dev_key = max(results, key=lambda key: results[key]["selected_on_dev"]["f1"])

    for idx, (key, data) in enumerate(sorted_items, start=1):
        cfg = EXPERIMENT_CONFIGS.get(key, {})
        clf_name = "LinearSVC" if cfg.get("classifier") == "linearsvc" else "LogReg"
        prep_name = "PyVi (Tách từ)" if cfg.get("use_pyvi") else "Mặc định (Âm tiết)"
        kind_name = cfg.get("kind", key).capitalize()

        dev_f1 = data["selected_on_dev"]["f1"]
        best_c = data["selected_on_dev"]["C"]
        test_acc = data["test"]["accuracy"]
        test_prec = data["test"]["precision"]
        test_rec = data["test"]["recall"]
        test_f1 = data["test"]["f1"]
        test_auc = data["test"]["roc_auc"]

        is_best = (key == best_key)
        f1_str = f"**{test_f1:.4f}**" if is_best else f"{test_f1:.4f}"
        auc_str = f"**{test_auc:.4f}**" if key == best_auc_key else f"{test_auc:.4f}"
        name_str = f"**{key} (F1 test cao nhất)**" if is_best else key

        row = (
            f"| {idx} | {name_str} ({kind_name}) | {clf_name} | {prep_name} | "
            f"{dev_f1:.4f} (C={best_c}) | {test_acc*100:.2f}% | {test_prec:.4f} | {test_rec:.4f} | {f1_str} | {auc_str} |"
        )
        rows.append(row)

    md_content = "\n".join(rows)

    full_report = f"""# BẢNG THỐNG KÊ TOÀN BỘ CÁC BIẾN THỂ TF-IDF

> Ngày chạy: Tự động sinh từ thực nghiệm  
> Tập dữ liệu: ViHOS Official Split (Train: 8.844 câu, Dev: 1.106 câu, Test: 1.106 câu)  
> Siêu tham số $C$ được dò tự động trên tập Dev qua lưới $C \\in [0.5, 1.0, 2.0]$.

{md_content}

## Phân tích kết quả thực nghiệm:
1. **Ảnh hưởng của thuật toán phân loại (LinearSVC vs Logistic Regression)**:
   - Đối chiếu từng cặp cùng đặc trưng và cùng cách tiền xử lý. Điểm LinearSVC dùng cho ROC-AUC là decision score.
2. **Ảnh hưởng của tiền xử lý tách từ tiếng Việt (PyVi)**:
   - PyVi là biến thể tiền xử lý. Trong cấu hình kết hợp, PyVi cũng thay đổi đầu vào char_wb.
3. **Mô hình xuất sắc nhất (Best Baseline)**:
   - F1 test cao nhất: **`{best_key}`** ({results[best_key]['test']['f1']:.4f}).
   - ROC-AUC test cao nhất: **`{best_auc_key}`** ({results[best_auc_key]['test']['roc_auc']:.4f}).
   - F1 dev cao nhất: **`{best_dev_key}`** ({results[best_dev_key]['selected_on_dev']['f1']:.4f}).
"""
    if output_md:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(full_report, encoding="utf-8")
        print(f"\n[+] Da luu bao cao thong ke chi tiet tai: {output_md}")

    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy và so sánh toàn bộ các biến thể TF-IDF")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/vihos"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/baselines"))
    parser.add_argument("--report-file", type=Path, default=Path("outputs/tfidf_benchmark_summary.md"))
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Bo qua buoc huan luyen, chi doc ket qua da co de sinh bao cao",
    )
    args = parser.parse_args()

    results_path = args.output_dir / "tfidf_results.json"

    if not args.skip_train or not results_path.exists():
        results = train_tfidf(args.data_dir, args.output_dir)
        # Cập nhật model_comparison.json
        build_comparison(Path("."))
    else:
        results = load_json(results_path)
        build_comparison(Path("."))

    report = generate_summary(results, args.report_file)
    print("\n" + "=" * 80)
    print(report)
    print("=" * 80)


if __name__ == "__main__":
    main()
