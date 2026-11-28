import joblib
import numpy as np
import urllib.request
from pathlib import Path
import matplotlib.pyplot as plt

from methodsBreast import RandomForest, train_RF, evaluate_model

def main():
    URL = "https://zenodo.org/records/10519652/files/breastmnist_128.npz?download=1"
    SOUBOR = Path("data") / "breastmnist_128.npz"
    SOUBOR.parent.mkdir(exist_ok=True)
    if not SOUBOR.exists():
        print("Downloading data...")
        urllib.request.urlretrieve(URL, SOUBOR)
        print("Data downloaded.")

    d = np.load(SOUBOR)
    X_tr, y_tr = d["train_images"], d["train_labels"].ravel()
    X_te, y_te = d["test_images"], d["test_labels"].ravel()
    #print("trénovací:", X_tr.shape, X_tr.dtype, "  testovací:", X_te.shape)
    #print(X_tr)

    # vykreslí 8 obrázků z trénovací množiny s popisky Malignant a Benign
    popisky = {0: "M", 1: "B"}
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        
        ax.imshow(X_tr[i].squeeze(), cmap="gray")
        ax.set_title(popisky[y_tr[i]])
        ax.axis("off")  # Skryje osy se souřadnicemi pixelů

    plt.tight_layout()
    plt.show()

    # Random forest -----------------------------------------------------------------
    max_depth_RF = 20
    #model_RF = train_RF(X_tr, y_tr, max_depth=max_depth_RF) # pro testování, aby se model natrénoval znovu pokaždé
    model_RF = RandomForest(X_tr, y_tr, max_depth=max_depth_RF)
    AUC, ACC = evaluate_model(X_te, y_te, model_RF)
    print(f"Random Forest - AUC: {AUC * 100:.2f}%, ACC: {ACC * 100:.2f}%")

if __name__ == "__main__":
    main()