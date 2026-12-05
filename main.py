import numpy as np
import urllib.request
from pathlib import Path
import matplotlib.pyplot as plt

from methodsBreast import RandomForest, RF_best_params, plot_tree_from_forest 
from methodsBreast import evaluate_model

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
    """
    # vykreslí 8 obrázků z trénovací množiny s popisky Malignant a Benign
    popisky = {0: "M", 1: "B"}
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        
        ax.imshow(X_tr[i].squeeze(), cmap="gray")
        ax.set_title(popisky[y_tr[i]])
        ax.axis("off")  # Skryje osy se souřadnicemi pixelů

    plt.tight_layout()
    plt.show()
    """
    # Random forest -----------------------------------------------------------------
    # zjištění nejlepších parametrů pro Random Forest
    #RF_best_params(X_tr, y_tr, X_te, y_te)

    # nastavení parametrů
    max_depth_RF = 15
    n_estimators_RF = 50
    min_samples_leaf_RF = 1
    max_features_RF = "log2"
    model_RF = RandomForest(X_tr, y_tr, 
                            max_depth=max_depth_RF, 
                            n_estimators=n_estimators_RF, 
                            min_samples_leaf=min_samples_leaf_RF, 
                            max_features=max_features_RF)
    AUC, ACC = evaluate_model(X_te, y_te, model_RF)
    print(f"Random Forest - AUC: {AUC * 100:.2f}%, ACC: {ACC * 100:.2f}%")

    plot_tree_from_forest(model_RF)

if __name__ == "__main__":
    main()