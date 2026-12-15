import os

import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes):
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_model(data, save_path, epochs=15, lr=1e-4, weight_decay=0.05, label_smoothing=0.1,
                history=None):
    """Train and save the best-validation-loss checkpoint.

    history: an optional list. When given, one dict is appended per epoch
    (epoch, train_loss, train_acc, val_loss, val_acc, chosen) and the row of the
    epoch the checkpoint was taken from is flagged. train.py uses it to write
    training_stats.xlsx; callers that do not pass it are unaffected.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = data["classes"]
    model = build_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=data["class_weights"].to(device),
                                    label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, data["train"], criterion, device, optimizer)
        scheduler.step()
        if data["val"] is not None:
            va_loss, va_acc = run_epoch(model, data["val"], criterion, device)
            watch = va_loss
            print(f"epoch {epoch}/{epochs}  train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}")
        else:
            va_loss = va_acc = None
            watch = tr_loss
            print(f"epoch {epoch}/{epochs}  train {tr_loss:.3f}/{tr_acc:.3f}")
        if watch < best:
            best = watch
            best_epoch = epoch
            torch.save({"state_dict": model.state_dict(), "classes": classes}, save_path)
        if history is not None:
            history.append({"epoch": epoch,
                            "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                            "val_loss": None if va_loss is None else round(va_loss, 4),
                            "val_acc": None if va_acc is None else round(va_acc, 4),
                            "chosen": False})
    if history is not None and best_epoch:
        history[best_epoch - 1]["chosen"] = True

    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    if data["test"] is not None:
        te_loss, te_acc = run_epoch(model, data["test"], criterion, device)
        print(f"test  loss {te_loss:.3f}  acc {te_acc:.3f}")
    return model