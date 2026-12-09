"""End-to-end CLI entrypoint for CIFAR-10 Traditional ML vs. CNN comparison."""

import argparse
import pandas as pd

from src.cnn import train_and_evaluate_cnn
from src.config import REPORTS_DIR
from src.data import load_cifar10_numpy, stratified_subset
from src.evaluate import compute_metrics
from src.features import FeaturePipeline, extract_handcrafted_features, extract_raw_pixels
from src.plots import (
    plot_cnn_training_curves,
    plot_compute_vs_accuracy,
    plot_confusion_matrices,
    plot_feature_ablation,
    plot_model_comparison,
    plot_pca_variance,
)
from src.traditional_models import build_traditional_models, train_and_time_sklearn


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 Traditional ML vs. CNN Benchmark")
    parser.add_argument(
        "--trad-subset",
        type=int,
        default=15000,
        help="Stratified training samples for traditional models (0 = full 45k).",
    )
    parser.add_argument(
        "--svm-subset",
        type=int,
        default=10000,
        help="Stratified training samples for RBF SVM to avoid O(n^3) CPU bottleneck.",
    )
    parser.add_argument("--epochs", type=int, default=25, help="CNN training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="CNN batch size.")
    parser.add_argument("--skip-cnn", action="store_true", help="Skip CNN training.")
    return parser.parse_args()


def main():
    args = parse_args()
    print("Loading CIFAR-10 dataset...")
    X_train, y_train, _, _, X_test, y_test = load_cifar10_numpy(val_size=5000)

    X_tr_sub, y_tr_sub = stratified_subset(X_train, y_train, args.trad_subset)
    print(f"Traditional ML training set size: {len(y_tr_sub)} | Test size: {len(y_test)}")

    # Prepare 3 feature representations
    raw_tr = extract_raw_pixels(X_tr_sub)
    raw_te = extract_raw_pixels(X_test)

    pipe_raw = FeaturePipeline(use_pca=False)
    X_tr_raw = pipe_raw.fit_transform(raw_tr)
    X_te_raw = pipe_raw.transform(raw_te)

    pipe_pca = FeaturePipeline(use_pca=True, pca_variance=0.95)
    X_tr_pca = pipe_pca.fit_transform(raw_tr)
    X_te_pca = pipe_pca.transform(raw_te)
    plot_pca_variance(pipe_pca.pca)
    print(f"PCA retained {pipe_pca.pca.n_components_} components for 95% variance.")

    hc_tr = extract_handcrafted_features(X_tr_sub, desc="Train HOG+Color+LBP")
    hc_te = extract_handcrafted_features(X_test, desc="Test HOG+Color+LBP")
    pipe_hc = FeaturePipeline(use_pca=False)
    X_tr_hc = pipe_hc.fit_transform(hc_tr)
    X_te_hc = pipe_hc.transform(hc_te)

    feature_sets = {
        "raw_pixels": (X_tr_raw, X_te_raw),
        "pca_95": (X_tr_pca, X_te_pca),
        "hog_color_lbp": (X_tr_hc, X_te_hc),
    }

    results = []
    best_trad_acc, best_trad_cm, best_trad_title = -1.0, None, ""

    for feat_name, (X_tr_f, X_te_f) in feature_sets.items():
        models = build_traditional_models()
        for model_name, model in models.items():
            if model_name == "SVM_RBF" and args.svm_subset and len(y_tr_sub) > args.svm_subset:
                X_fit, y_fit = stratified_subset(X_tr_f, y_tr_sub, args.svm_subset)
            else:
                X_fit, y_fit = X_tr_f, y_tr_sub

            print(f"Training {model_name} on {feat_name} (n={len(y_fit)}, d={X_fit.shape[1]})...")
            y_pred, tr_t, inf_t = train_and_time_sklearn(model, X_fit, y_fit, X_te_f)
            summary, per_class_df, cm = compute_metrics(
                model_name, feat_name, y_test, y_pred, tr_t, inf_t
            )
            results.append(summary)
            per_class_df.to_csv(REPORTS_DIR / f"per_class_{model_name}_{feat_name}.csv")
            print(f"  -> Acc: {summary['accuracy']:.4f} | Macro-F1: {summary['macro_f1']:.4f} | Time: {tr_t:.1f}s")

            if summary["accuracy"] > best_trad_acc:
                best_trad_acc = summary["accuracy"]
                best_trad_cm = cm
                best_trad_title = f"{model_name} ({feat_name})"

    cm_cnn = None
    if not args.skip_cnn:
        print(f"\nTraining CifarResNet CNN for {args.epochs} epochs...")
        y_true_cnn, y_pred_cnn, tr_t, inf_t, history = train_and_evaluate_cnn(
            epochs=args.epochs, batch_size=args.batch_size
        )
        summary, per_class_df, cm_cnn = compute_metrics(
            "CifarResNet_CNN", "end_to_end_rgb", y_true_cnn, y_pred_cnn, tr_t, inf_t
        )
        results.append(summary)
        per_class_df.to_csv(REPORTS_DIR / "per_class_CifarResNet_CNN.csv")
        plot_cnn_training_curves(history)
        print(f"  -> CNN Acc: {summary['accuracy']:.4f} | Macro-F1: {summary['macro_f1']:.4f} | Time: {tr_t:.1f}s")

    df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    df.to_csv(REPORTS_DIR / "results_summary.csv", index=False)
    print("\n=== Summary Table ===")
    print(df.to_string(index=False))

    plot_feature_ablation(df)
    plot_model_comparison(df)
    plot_compute_vs_accuracy(df)
    plot_confusion_matrices(best_trad_cm, best_trad_title, cm_cnn)
    print(f"\nSaved all reports and figures to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
