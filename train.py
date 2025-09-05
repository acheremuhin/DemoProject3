# train.py
# PyTorch + Optuna + MLflow (воспроизводимый запуск локально и через mlflow run)
import os
import json
import random
import pathlib
import contextlib
from typing import Tuple

# ---- графика без GUI ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import joblib

import optuna
from optuna.samplers import TPESampler

import mlflow

# ======================
# 1) Детерминизм
# ======================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ======================
# 2) Данные (Iris)
# ======================
def load_data(random_state: int = SEED) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, list]:
    iris = load_iris()
    X = iris.data.astype(np.float32)
    y = iris.target.astype(np.int64)
    target_names = list(iris.target_names)

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, scaler, target_names


# ======================
# 3) Модель MLP
# ======================
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, n_layers: int, dropout: float):
        super().__init__()
        layers = []
        last = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(last, hidden), nn.ReLU(), nn.Dropout(dropout)]
            last = hidden
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ======================
# 4) Обучение одной модели
# ======================
def train_one(model: nn.Module,
              X_train: torch.Tensor,
              y_train: torch.Tensor,
              lr: float,
              batch_size: int,
              epochs: int) -> list:
    """Обучение; возвращает список средних train loss по эпохам."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Детерминированный DataLoader (shuffle=True с фиксированным генератором)
    g = torch.Generator()
    g.manual_seed(SEED)
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    losses = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * xb.size(0)
        ep_loss /= len(train_ds)
        losses.append(ep_loss)
        # Логируем метрику эпохи в активный run (если он есть)
        if mlflow.active_run() is not None:
            mlflow.log_metric("train_loss", float(ep_loss), step=ep)
    return losses


# ======================
# 5) Optuna objective (trial)
# ======================
def objective(trial: optuna.Trial,
              X_train_t: torch.Tensor,
              y_train_t: torch.Tensor,
              X_test_t: torch.Tensor,
              y_test: np.ndarray,
              in_dim: int,
              out_dim: int,
              target_names: list) -> float:
    # Гиперпараметры
    n_layers = trial.suggest_int("n_layers", 1, 3)
    hidden = trial.suggest_int("hidden", 8, 64, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.5, step=0.1)
    lr = trial.suggest_float("lr", 1e-4, 5e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    epochs = trial.suggest_int("epochs", 30, 200)

    # Если внешний run уже активен — логируем trial как nested; иначе просто стартуем обычный run
    is_nested = mlflow.active_run() is not None
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=is_nested):
        mlflow.log_params({
            "n_layers": n_layers, "hidden": hidden, "dropout": dropout,
            "lr": lr, "batch_size": batch_size, "epochs": epochs
        })

        model = MLP(in_dim=in_dim, out_dim=out_dim, hidden=hidden, n_layers=n_layers, dropout=dropout)
        losses = train_one(model, X_train_t, y_train_t, lr, batch_size, epochs)

        # Валидация
        model.eval()
        with torch.no_grad():
            logits = model(X_test_t)
            y_pred = torch.argmax(logits, dim=1).cpu().numpy()
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", float(acc))

        # --- Артефакты ---
        artifacts_dir = pathlib.Path("artifacts/plots")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Кривая обучения
        fig = plt.figure(figsize=(6, 4))
        plt.plot(range(1, epochs + 1), losses)
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("Loss curve")
        loss_path = artifacts_dir / "loss_curve.png"
        fig.savefig(loss_path.as_posix(), dpi=150, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(loss_path.as_posix())

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=target_names)
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        disp.plot(ax=ax2, colorbar=False)
        cm_path = artifacts_dir / "confusion_matrix.png"
        fig2.savefig(cm_path.as_posix(), dpi=150, bbox_inches="tight")
        plt.close(fig2)
        mlflow.log_artifact(cm_path.as_posix())

        # Сохранение state_dict модели
        model_file = pathlib.Path("artifacts") / "model_trial.pt"
        torch.save(model.state_dict(), model_file.as_posix())
        mlflow.log_artifact(model_file.as_posix())

        return acc


# ======================
# 6) main(): аккуратно работаем с внешним run
# ======================
def main():
    # Загружаем данные
    X_train, X_test, y_train, y_test, scaler, target_names = load_data(SEED)
    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_test_t = torch.from_numpy(X_test)

    in_dim = X_train.shape[1]
    out_dim = len(np.unique(y_train))

    # Если запущено как MLflow Project, внешний run уже создан → ничего не стартуем
    in_project = os.environ.get("MLFLOW_RUN_ID") is not None
    if in_project:
        run_ctx = contextlib.nullcontext()
    else:
        # Обычный запуск python train.py
        mlflow.set_experiment("mlflow-optuna-iris")
        run_ctx = mlflow.start_run(run_name="optuna_study")

    with run_ctx:
        # Сохраним scaler как общий артефакт «внешнего» run
        pathlib.Path("artifacts").mkdir(exist_ok=True)
        scaler_path = pathlib.Path("artifacts") / "scaler.pkl"
        joblib.dump(scaler, scaler_path.as_posix())
        if mlflow.active_run() is not None:
            mlflow.log_artifact(scaler_path.as_posix())

        # Оптимизация Optuna (фиксируем seed)
        sampler = TPESampler(seed=SEED)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(
            lambda tr: objective(
                tr, X_train_t, y_train_t, X_test_t, y_test, in_dim, out_dim, target_names
            ),
            n_trials=20,
            n_jobs=1,
            show_progress_bar=False
        )

        best = study.best_trial
        if mlflow.active_run() is not None:
            mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
            mlflow.log_metric("best_accuracy", float(best.value))

            summary = {
                "best_accuracy": best.value,
                "best_params": best.params,
                "n_trials": len(study.trials)
            }
            summary_path = pathlib.Path("artifacts") / "optuna_summary.json"
            with open(summary_path.as_posix(), "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            mlflow.log_artifact(summary_path.as_posix())

        # На всякий случай — печать лучшего результата в консоль
        print("[Optuna] best_accuracy:", best.value)
        print("[Optuna] best_params:", best.params)


if __name__ == "__main__":
    main()
