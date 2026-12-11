"""Train on known data, select on validation and calibrate on a third role."""

from pathlib import Path
import random

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss
import torch
from torch import nn

from fitvision.equipment.sources import write_json
from fitvision.recognition.sequence import CLASSES, FeatureScale, aggregate
from fitvision.research.recognition import channels
from fitvision.research.temporal import calibrated
from .models import network

ARMS = ("logistic", "lightgbm", "gru", "tcn", "transformer", "skeleton-graph")


def seed_cpu(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def macro(labels, predictions):
    return float(f1_score(labels, predictions, labels=np.unique(labels), average="macro", zero_division=0))


def encode(scale, windows, arm):
    raw = channels(windows, "v1" if arm == "skeleton-graph" else "expanded")
    encoded = scale.encode(raw)
    return aggregate(encoded) if arm in ("logistic", "lightgbm") else encoded


def save_network(model, path, scale, width, arm, steps, epoch):
    torch.save({"state": model.state_dict(), "width": width, "kind": arm, "steps": steps,
                "mean": torch.from_numpy(scale.mean), "std": torch.from_numpy(scale.std), "epoch": epoch}, path)


def fit(arm, train, validation, calibration, output: Path, config):
    if arm not in ARMS:
        raise ValueError("Unknown experiment arm.")
    seed, width, max_epochs, patience = (config[key] for key in ("seed", "width", "epochs", "patience"))
    seed_cpu(seed)
    x, y = train["values"], train["y"].astype(np.int64)
    if set(y) != set(range(len(CLASSES))):
        raise ValueError("Train requires all exercise classes.")
    scale = FeatureScale.fit(channels(x, "v1" if arm == "skeleton-graph" else "expanded"))
    x = encode(scale, x, arm)
    v = encode(scale, validation["values"], arm)
    c = encode(scale, calibration["values"], arm)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "scale.npz", mean=scale.mean, std=scale.std)
    curves, epoch_selected = [], None
    if arm == "logistic":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(C=.45, class_weight="balanced", max_iter=600, random_state=seed)
        model.fit(x, y)
        np.savez_compressed(output / "model.npz", weight=model.coef_, bias=model.intercept_)
        predict = model.predict_proba
    elif arm == "lightgbm":
        from lightgbm import LGBMClassifier, early_stopping
        model = LGBMClassifier(n_estimators=150, max_depth=5, num_leaves=15, learning_rate=.05,
                              min_child_samples=8, class_weight="balanced", random_state=seed,
                              n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
        model.fit(x, y, eval_set=[(v, validation["y"])], eval_metric="multi_logloss",
                  callbacks=[early_stopping(15, verbose=False)])
        model.booster_.save_model(str(output / "model.txt"))
        epoch_selected = model.best_iteration_
        curves = [{"epoch": i+1, "validation_loss": value} for i, value in enumerate(model.evals_result_["valid_0"]["multi_logloss"])]
        predict = model.booster_.predict
    else:
        model = network(arm, x.shape[-1], width, len(CLASSES), x.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=.00015)
        weight = torch.tensor((len(y)/(len(CLASSES)*np.bincount(y))) ** .5, dtype=torch.float32)
        loss = nn.CrossEntropyLoss(weight=weight)
        X, Y = torch.from_numpy(x), torch.from_numpy(y)
        V = torch.from_numpy(v)
        Vy = torch.from_numpy(validation["y"].astype(np.int64))
        best = -1.
        for epoch in range(1, max_epochs+1):
            model.train()
            losses = []
            rate = optimizer.param_groups[0]["lr"]
            for rows in torch.randperm(len(x)).split(config["batch"]):
                optimizer.zero_grad()
                cost = loss(model(X[rows]), Y[rows])
                cost.backward()
                optimizer.step()
                losses.append(float(cost.detach()))
            model.eval()
            with torch.inference_mode():
                logits = model(V)
                score = macro(validation["y"], logits.argmax(-1).numpy())
                validation_loss = float(loss(logits, Vy))
            curves.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": validation_loss,
                           "validation_macro_f1": score, "learning_rate": rate})
            if score > best:
                best, epoch_selected = score, epoch
                save_network(model, output / "model.pt", scale, width, arm, x.shape[1], epoch)
            if epoch - epoch_selected >= patience:
                break
            schedule.step()
        state = torch.load(output / "model.pt", weights_only=True)
        model.load_state_dict(state["state"])
        model.eval()
        def predict(rows):
            with torch.inference_mode():
                return model(torch.from_numpy(rows)).softmax(-1).numpy()
    vp = predict(v)
    cp = predict(c)
    if not curves:
        curves = [{"epoch": 1, "validation_loss": log_loss(validation["y"], vp, labels=range(len(CLASSES)))}]
    target = calibration["y"]
    temperature = float(minimize_scalar(lambda t: -np.log(calibrated(cp, t)[np.arange(len(target)),target]).mean(),
                                        bounds=(.3,4.),method="bounded").x)
    refined = calibrated(cp, temperature)
    threshold = max((.40,.50,.60,.70,.80,.90), key=lambda t: (
        macro(target, np.where(refined.max(1)>=t,refined.argmax(1),len(CLASSES))), -t))
    report = {"arm": arm, "validation_macro_f1": macro(validation["y"], vp.argmax(1)),
              "epoch_selected": epoch_selected, "temperature": temperature, "threshold": threshold,
              "calibration_log_loss_before": log_loss(target, cp, labels=range(len(CLASSES))),
              "calibration_log_loss_after": log_loss(target, refined, labels=range(len(CLASSES))),
              "curves": curves, "inputs": x.shape[-1], "train_windows": len(x)}
    write_json(output / "metrics.json", report)
    return report


def load_inference(arm, folder: Path):
    with np.load(folder / "scale.npz", allow_pickle=False) as array:
        scale = FeatureScale(array["mean"],array["std"])
    if arm == "logistic":
        with np.load(folder / "model.npz",allow_pickle=False) as data:
            weight,bias = data["weight"],data["bias"]
        def predict(x):
            score = encode(scale,x,arm) @ weight.T + bias
            e = np.exp(score-score.max(1,keepdims=True))
            return e/e.sum(axis=1,keepdims=True)
    elif arm == "lightgbm":
        from lightgbm import Booster
        model = Booster(model_file=str(folder / "model.txt"))
        def predict(x):
            return model.predict(encode(scale,x,arm),num_threads=1)
    else:
        state = torch.load(folder / "model.pt", weights_only=True)
        model = network(arm, len(scale.mean)*2, state["width"], len(CLASSES), state["steps"])
        model.load_state_dict(state["state"])
        model.eval()
        def predict(x):
            with torch.inference_mode():
                return model(torch.from_numpy(encode(scale,x,arm))).softmax(-1).numpy()
    return predict
