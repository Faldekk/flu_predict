"""Kontrolowane eksperymenty diagnostyczne, bez strojenia na zewnętrznym teście."""

from pathlib import Path
import numpy as np
import pandas as pd
from ..data import OUTPUT, atomic_write
from .walk_forward import walk_forward
from .metrics import metrics
from ..models import create_model
from ..models.machine_learning import EpidemicModel, SeparateDiseaseModel


def diagnose(data, output=None, folds=3):
    """Stałe warianty, wspólne daty; raport nie jest niezależnym testem końcowym."""
    output = Path(output or OUTPUT / "v2")
    variants = {
        "hgb_joint": lambda: EpidemicModel(),
        "hgb_small": lambda: EpidemicModel(max_leaf_nodes=7, max_iter=60),
        "hgb_large": lambda: EpidemicModel(max_leaf_nodes=31, max_iter=150),
        "hgb_no_seasonal": lambda: EpidemicModel(
            drop_features=["seasonal_log", "target_sin", "target_cos"]
        ),
        "hgb_no_trend": lambda: EpidemicModel(
            drop_features=["change1", "change3", "std4"]
        ),
        "hgb_separate_diseases": SeparateDiseaseModel,
        "ridge_alpha10": lambda: create_model("ridge", alpha=10),
        "ridge_alpha100": lambda: create_model("ridge", alpha=100),
        "ridge_alpha1000": lambda: create_model("ridge", alpha=1000),
    }
    rows = []
    for fold in walk_forward(data, folds=folds):
        for name, factory in variants.items():
            for window in (52, 104, None) if name == "hgb_joint" else (None,):
                training = fold.training
                if window is not None:
                    training = training[
                        training.origin >= fold.origin - pd.Timedelta(weeks=window)
                    ]
                if training.empty:
                    continue
                model = factory().fit(training, fold.history)
                train = training.copy()
                train["prediction"] = model.predict(training)
                valid = fold.testing.copy()
                valid["prediction"] = model.predict(valid)
                for disease in sorted(valid.disease.unique()):
                    tr = train[train.disease == disease]
                    va = valid[valid.disease == disease]
                    train_loss, valid_loss = metrics(tr)["MAE"], metrics(va)["MAE"]
                    rows.append(
                        {
                            "model": name,
                            "fold": fold.number,
                            "origin": fold.origin,
                            "disease": disease,
                            "window_weeks": window or -1,
                            "training_rows": len(tr),
                            "train_MAE": train_loss,
                            "validation_MAE": valid_loss,
                            "generalization_gap": valid_loss - train_loss,
                        }
                    )
    result = pd.DataFrame(rows)
    atomic_write(
        output / "overfitting_report.csv", result.to_csv(index=False).encode("utf-8")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    learning = result[result.model == "hgb_joint"]
    for ax, disease in zip(axes, sorted(result.disease.unique())):
        group = learning[learning.disease == disease].sort_values("training_rows")
        ax.scatter(group.training_rows, group.train_MAE, label="Trening")
        ax.scatter(group.training_rows, group.validation_MAE, label="Walidacja")
        ax.set_title(disease)
        ax.set_xlabel("Wiersze treningowe")
        ax.set_ylabel("MAE /100k")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=140)
    plt.close(fig)
    print(
        result.groupby(["model", "disease"])[
            ["train_MAE", "validation_MAE", "generalization_gap"]
        ]
        .mean()
        .round(3)
    )
    print(
        "Luka trening–walidacja sama nie rozstrzyga o przeuczeniu; okna są skorelowane."
    )
    return result
