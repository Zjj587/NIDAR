"""Input inspection and action-loss plots; neither is a success-rate metric."""
import cv2
import numpy as np


def bank_preview(bank, path):
    canvas = np.full((310, 768, 3), 24, np.uint8)
    raw = bank[:3].transpose(1, 2, 0)
    normalized = bank[7:10].transpose(1, 2, 0)
    views = [raw, normalized] + [cv2.cvtColor(bank[i], cv2.COLOR_GRAY2RGB) for i in (3, 4, 5, 6)]
    labels = ("RGB", "Normalized RGB", "Depth", "Raw RGB grayscale", "Pseudo-NIR", "IRNet R raw")
    for i, (value, label) in enumerate(zip(views, labels)):
        x, y = (i % 3)*256, (i // 3)*155
        canvas[y+24:y+152, x+64:x+192] = cv2.cvtColor(value, cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, label, (x+10, y+17), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError("Could not write input preview")


def loss_curve(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for key, label in (("train_bc_mse", "Train action MSE"), ("val_normalized_mse", "Validation action MSE")):
        ax.plot([r["epoch"] for r in history], [r[key] for r in history], label=label)
    ax.set(xlabel="Epoch", ylabel="Normalized action MSE")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
