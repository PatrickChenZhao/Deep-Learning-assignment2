"""
Strict train/test hand-gesture recognition experiment.

This script is designed for an academic comparison of stacking algorithms in
ensemble learning. It deliberately keeps the original training dataset and the
out-of-distribution test dataset separate:

    Train: ./gesture_data_sample/   # original, well-lit, same-subject data
    Test:  ./test_data_sample/      # OOD, dim lighting, different subjects

It extracts MediaPipe hand landmarks independently from both directories, trains
exactly three classifiers on the training set, evaluates them only on the OOD
test set, and writes publication-ready metrics and confusion-matrix figures.

Run:
    python gesture_stacking_experiment.py
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import joblib
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import seaborn as sns
from sklearn.base import ClassifierMixin
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT_DIR = Path(__file__).resolve().parent
TRAIN_DATA_DIR = ROOT_DIR / "gesture_data_sample"
TEST_DATA_DIR = ROOT_DIR / "test_data_sample"
OUTPUT_DIR = ROOT_DIR / "paper_outputs"

RANDOM_STATE = 42

# The experiment is intentionally framed as a 15-class classification problem.
# Folders outside this list are ignored. This keeps labels aligned between the
# original train set, the new OOD test set, and the paper figures.
CLASS_LABELS: list[str] = [
    "clasp",
    "down",
    "home",
    "lb",
    "left",
    "leftrunning",
    "lt",
    "paper",
    "rb",
    "right",
    "rock",
    "rt",
    "scissors",
    "thumb",
    "up",
]

# Preserve canonical labels even when a folder contains a spelling variation.
LABEL_ALIASES = {
    "leftruning": "leftrunning",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FEATURE_COLUMN_NAMES = [
    f"landmark_{landmark_id:02d}_{axis}"
    for landmark_id in range(21)
    for axis in ("x", "y", "z")
]


@dataclass(frozen=True)
class DatasetSplit:
    """Container for one extracted dataset split."""

    name: str
    X: np.ndarray
    y: np.ndarray
    image_paths: list[Path]
    skipped_images: int


def configure_logging() -> None:
    """Use concise, timestamped logs for long MediaPipe extraction runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def canonical_label(folder_name: str) -> str:
    """Normalize folder names to the canonical 15-class label set."""
    normalized = folder_name.strip().lower()
    return LABEL_ALIASES.get(normalized, normalized)


def is_image_file(path: Path) -> bool:
    """Return True if the path is a supported image file."""
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def iter_labeled_images(dataset_dir: Path) -> list[tuple[Path, str]]:
    """
    Collect image paths from valid class folders.

    The split directory is traversed independently, so no test image can leak
    into training. Unsupported folders, such as a background/none class, are
    skipped because the required experiment has exactly 15 gesture categories.
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    items: list[tuple[Path, str]] = []
    for class_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        label = canonical_label(class_dir.name)
        if label not in CLASS_LABELS:
            logging.warning("Skipping unsupported folder: %s", class_dir)
            continue

        for image_path in sorted(class_dir.rglob("*")):
            if is_image_file(image_path):
                items.append((image_path, label))

    if not items:
        raise RuntimeError(f"No supported images were found under: {dataset_dir}")
    return items


def extract_landmark_vector(
    image_path: Path,
    hands_detector: mp.solutions.hands.Hands,
) -> np.ndarray | None:
    """
    Extract a flattened 21-landmark MediaPipe feature vector from one image.

    MediaPipe returns 21 hand landmarks, each with x, y, and z coordinates. The
    final feature vector has shape (63,). For better cross-subject and
    cross-camera generalization, coordinates are represented relative to the
    wrist landmark and divided by the wrist-to-middle-finger-MCP distance. The
    wrist remains in the vector as (0, 0, 0), so the model still receives all
    21 landmarks requested for the experiment.
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        logging.warning("Skipping unreadable image: %s", image_path)
        return None

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(image_rgb)
    if not results.multi_hand_landmarks:
        logging.debug("No hand detected: %s", image_path)
        return None

    landmarks = results.multi_hand_landmarks[0].landmark
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    scale = float(
        np.sqrt(
            (middle_mcp.x - wrist.x) ** 2
            + (middle_mcp.y - wrist.y) ** 2
            + (middle_mcp.z - wrist.z) ** 2
        )
    )
    scale = max(scale, 1e-6)

    features: list[float] = []
    for landmark in landmarks:
        features.extend(
            [
                (landmark.x - wrist.x) / scale,
                (landmark.y - wrist.y) / scale,
                (landmark.z - wrist.z) / scale,
            ]
        )

    vector = np.asarray(features, dtype=np.float32)
    if vector.shape != (63,):
        logging.warning("Invalid feature shape for %s: %s", image_path, vector.shape)
        return None
    return vector


def extract_split_features(split_name: str, dataset_dir: Path) -> DatasetSplit:
    """
    Extract MediaPipe features for one split without touching any other split.

    The same detector configuration is used for train and test to ensure that
    measured differences come from the data distribution and model behavior,
    not from preprocessing changes.
    """
    image_items = iter_labeled_images(dataset_dir)
    features: list[np.ndarray] = []
    labels: list[str] = []
    accepted_paths: list[Path] = []
    skipped_images = 0

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as hands_detector:
        for index, (image_path, label) in enumerate(image_items, start=1):
            vector = extract_landmark_vector(image_path, hands_detector)
            if vector is None:
                skipped_images += 1
                continue

            features.append(vector)
            labels.append(label)
            accepted_paths.append(image_path)

            if index % 500 == 0:
                logging.info(
                    "%s extraction progress: %d/%d images processed",
                    split_name,
                    index,
                    len(image_items),
                )

    if not features:
        raise RuntimeError(f"No valid MediaPipe landmark rows were extracted from {dataset_dir}")

    split = DatasetSplit(
        name=split_name,
        X=np.vstack(features),
        y=np.asarray(labels, dtype=object),
        image_paths=accepted_paths,
        skipped_images=skipped_images,
    )
    validate_split(split)
    return split


def validate_split(split: DatasetSplit) -> None:
    """Fail early if a split is missing required classes or has malformed data."""
    if split.X.ndim != 2 or split.X.shape[1] != 63:
        raise ValueError(f"{split.name} has invalid feature shape: {split.X.shape}")

    present_labels = set(split.y.tolist())
    missing_labels = [label for label in CLASS_LABELS if label not in present_labels]
    if missing_labels:
        raise ValueError(
            f"{split.name} split is missing required labels: {missing_labels}. "
            "Each of the 15 classes must be represented after MediaPipe extraction."
        )


def write_feature_cache(split: DatasetSplit, output_dir: Path) -> None:
    """
    Save extracted features for auditability and reproducibility.

    These files are not used to mix train and test data. They are written only
    after each split has been extracted independently.
    """
    output_path = output_dir / f"{split.name}_features.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", *FEATURE_COLUMN_NAMES, "label"])
        for image_path, feature_row, label in zip(split.image_paths, split.X, split.y):
            writer.writerow([str(image_path), *feature_row.tolist(), label])
    logging.info("Saved %s feature cache: %s", split.name, output_path)


def class_distribution(y: Iterable[str]) -> dict[str, int]:
    """Return class counts in stable label order."""
    y_array = np.asarray(list(y), dtype=object)
    return {label: int(np.sum(y_array == label)) for label in CLASS_LABELS}


def log_split_summary(split: DatasetSplit) -> None:
    """Print class-count information that is useful in a methods section."""
    logging.info(
        "%s split: %d valid samples, %d skipped images, feature shape=%s",
        split.name,
        len(split.y),
        split.skipped_images,
        split.X.shape,
    )
    logging.info("%s class distribution: %s", split.name, class_distribution(split.y))


def build_models() -> dict[str, ClassifierMixin]:
    """
    Define exactly the three comparative models required by the experiment.

    StandardScaler is placed inside each pipeline so scaling parameters are
    learned only from training folds/training data. This avoids subtle leakage
    when StackingClassifier creates cross-validated meta-features.
    """
    svm = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    knn = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]
    )

    stack_base_svm = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    stack_base_mlp = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    batch_size=128,
                    learning_rate_init=1e-3,
                    max_iter=500,
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    stacking = StackingClassifier(
        estimators=[
            ("svm", stack_base_svm),
            ("mlp", stack_base_mlp),
        ],
        final_estimator=LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        stack_method="auto",
        n_jobs=-1,
        passthrough=False,
    )

    return {
        "SVM": svm,
        "KNN": knn,
        "Stacking Ensemble": stacking,
    }


def train_models(
    models: dict[str, ClassifierMixin],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, ClassifierMixin]:
    """Fit every model on the original training split only."""
    trained_models: dict[str, ClassifierMixin] = {}
    for model_name, model in models.items():
        logging.info("Training %s", model_name)
        model.fit(X_train, y_train)
        trained_models[model_name] = model
    return trained_models


def evaluate_models(
    models: dict[str, ClassifierMixin],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[list[dict[str, float | str]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Evaluate all models on the untouched OOD test split.

    Macro-averaged scores are emphasized because each class should contribute
    equally in a 15-class gesture-recognition paper, regardless of support.
    """
    metrics_rows: list[dict[str, float | str]] = []
    confusion_matrices: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred
        confusion_matrices[model_name] = confusion_matrix(
            y_test,
            y_pred,
            labels=CLASS_LABELS,
        )

        row = {
            "model": model_name,
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_precision": precision_score(
                y_test,
                y_pred,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            ),
            "macro_recall": recall_score(
                y_test,
                y_pred,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            ),
            "macro_f1": f1_score(
                y_test,
                y_pred,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            ),
        }
        metrics_rows.append(row)
        logging.info(
            "%s | accuracy=%.4f macro_f1=%.4f macro_precision=%.4f macro_recall=%.4f",
            model_name,
            row["accuracy"],
            row["macro_f1"],
            row["macro_precision"],
            row["macro_recall"],
        )

    return metrics_rows, confusion_matrices, predictions


def write_metrics_report(
    metrics_rows: list[dict[str, float | str]],
    predictions: dict[str, np.ndarray],
    y_test: np.ndarray,
    output_dir: Path,
) -> None:
    """Write CSV and text metric reports suitable for tables and appendices."""
    metrics_csv = output_dir / "metrics_comparison.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics_rows)

    metrics_txt = output_dir / "metrics_report.txt"
    with metrics_txt.open("w", encoding="utf-8") as text_file:
        text_file.write("Hand Gesture Recognition OOD Evaluation\n")
        text_file.write("=" * 48 + "\n\n")
        text_file.write("Overall comparison\n")
        text_file.write("-" * 18 + "\n")
        for row in metrics_rows:
            text_file.write(
                f"{row['model']}: "
                f"accuracy={row['accuracy']:.4f}, "
                f"macro_precision={row['macro_precision']:.4f}, "
                f"macro_recall={row['macro_recall']:.4f}, "
                f"macro_f1={row['macro_f1']:.4f}\n"
            )

        text_file.write("\nPer-class classification reports\n")
        text_file.write("-" * 32 + "\n")
        for model_name, y_pred in predictions.items():
            text_file.write(f"\n[{model_name}]\n")
            text_file.write(
                classification_report(
                    y_test,
                    y_pred,
                    labels=CLASS_LABELS,
                    target_names=CLASS_LABELS,
                    digits=4,
                    zero_division=0,
                )
            )
            text_file.write("\n")

    logging.info("Saved metrics CSV: %s", metrics_csv)
    logging.info("Saved metrics text report: %s", metrics_txt)


def write_confusion_matrix_csv(
    confusion_matrices: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Save raw confusion-matrix values for reproducible plotting."""
    output_path = output_dir / "confusion_matrix_values.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["model", "actual_label", "predicted_label", "count"])
        for model_name, matrix in confusion_matrices.items():
            for row_index, actual_label in enumerate(CLASS_LABELS):
                for col_index, predicted_label in enumerate(CLASS_LABELS):
                    writer.writerow(
                        [
                            model_name,
                            actual_label,
                            predicted_label,
                            int(matrix[row_index, col_index]),
                        ]
                    )
    logging.info("Saved confusion-matrix CSV: %s", output_path)


def plot_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """
    Draw a 1x3 high-resolution confusion-matrix comparison figure.

    The figure is intentionally wide and uses small but readable tick labels so
    all 15 classes remain legible in a paper or project report.
    """
    sns.set_theme(style="white", font_scale=0.85)
    figure, axes = plt.subplots(nrows=1, ncols=3, figsize=(24, 7), constrained_layout=True)

    for axis, (model_name, matrix) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            matrix,
            ax=axis,
            cmap="Blues",
            annot=True,
            fmt="d",
            cbar=False,
            square=True,
            linewidths=0.25,
            linecolor="white",
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            annot_kws={"fontsize": 6},
        )
        axis.set_title(model_name, fontsize=13, pad=10)
        axis.set_xlabel("Predicted label", fontsize=10)
        axis.set_ylabel("True label", fontsize=10)
        axis.tick_params(axis="x", labelrotation=45, labelsize=8)
        axis.tick_params(axis="y", labelrotation=0, labelsize=8)

    figure.suptitle(
        "OOD Test Confusion Matrix Comparison",
        fontsize=16,
        y=1.03,
    )

    png_path = output_dir / "confusion_matrix_comparison.png"
    pdf_path = output_dir / "confusion_matrix_comparison.pdf"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(figure)

    logging.info("Saved confusion-matrix PNG: %s", png_path)
    logging.info("Saved confusion-matrix PDF: %s", pdf_path)


def save_models(models: dict[str, ClassifierMixin], output_dir: Path) -> None:
    """Persist fitted models so the exact experiment can be inspected later."""
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for model_name, model in models.items():
        safe_name = model_name.lower().replace(" ", "_")
        model_path = model_dir / f"{safe_name}.joblib"
        joblib.dump(model, model_path)
        logging.info("Saved model: %s", model_path)


def write_experiment_metadata(
    train_split: DatasetSplit,
    test_split: DatasetSplit,
    output_dir: Path,
) -> None:
    """Record split-level metadata for reproducibility."""
    metadata = {
        "random_state": RANDOM_STATE,
        "feature_definition": "21 MediaPipe hand landmarks x/y/z, wrist-relative and scale-normalized, flattened to 63 values",
        "train_directory": str(TRAIN_DATA_DIR),
        "test_directory": str(TEST_DATA_DIR),
        "class_labels": CLASS_LABELS,
        "label_aliases": LABEL_ALIASES,
        "train_samples": int(len(train_split.y)),
        "test_samples": int(len(test_split.y)),
        "train_skipped_images": int(train_split.skipped_images),
        "test_skipped_images": int(test_split.skipped_images),
        "train_class_distribution": class_distribution(train_split.y),
        "test_class_distribution": class_distribution(test_split.y),
    }

    metadata_path = output_dir / "experiment_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logging.info("Saved experiment metadata: %s", metadata_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for reproducible local runs."""
    parser = argparse.ArgumentParser(
        description="Train SVM, KNN, and Stacking models with strict OOD test separation.",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=TRAIN_DATA_DIR,
        help="Training image directory. Defaults to ./gesture_data_sample/.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=TEST_DATA_DIR,
        help="OOD test image directory. Defaults to ./test_data_sample/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for metrics, figures, feature caches, and fitted models.",
    )
    parser.add_argument(
        "--skip-model-save",
        action="store_true",
        help="Do not write fitted joblib models to disk.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full strict-separation experiment."""
    configure_logging()
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Starting strict train/test hand-gesture experiment")
    logging.info("Train directory: %s", args.train_dir.resolve())
    logging.info("OOD test directory: %s", args.test_dir.resolve())
    logging.info("Output directory: %s", output_dir)

    train_split = extract_split_features("train", args.train_dir.resolve())
    test_split = extract_split_features("test", args.test_dir.resolve())

    log_split_summary(train_split)
    log_split_summary(test_split)
    write_feature_cache(train_split, output_dir)
    write_feature_cache(test_split, output_dir)
    write_experiment_metadata(train_split, test_split, output_dir)

    models = build_models()
    trained_models = train_models(models, train_split.X, train_split.y)

    metrics_rows, confusion_matrices, predictions = evaluate_models(
        trained_models,
        test_split.X,
        test_split.y,
    )

    write_metrics_report(metrics_rows, predictions, test_split.y, output_dir)
    write_confusion_matrix_csv(confusion_matrices, output_dir)
    plot_confusion_matrices(confusion_matrices, output_dir)

    if not args.skip_model_save:
        save_models(trained_models, output_dir)

    logging.info("Experiment completed successfully")


if __name__ == "__main__":
    main()
