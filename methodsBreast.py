from pathlib import Path

import joblib
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def flatten(X):
    """ 
    Funkce na převod 3D pole na 2D pole (aby bylo mozné použít scikit)
    """
    return X.reshape(X.shape[0], -1)

def RandomForest(X_tr, y_tr, max_depth):
    """
    Funkce která volá model Random Forest
    """
    # pokud model existuje, načte ho z disku, jinak ho natrénuje
    if Path("model_RF.joblib").exists():
        print("Loading Random Forest model from disk...")
        model_RF = joblib.load("model_RF.joblib")
    else:
        model_RF = train_RF(X_tr, y_tr, max_depth=max_depth)

    return model_RF

def train_RF(X_tr, y_tr, max_depth):
    """
    Funkce která trénuje model Random Forest a uloží ho na disk
    """
    print(f"Training Random Forest with max_depth = {max_depth}...")
    X_tr = flatten(X_tr)

    RF = RandomForestClassifier(
        n_estimators=100, # počet stromů v lese!!!
        min_samples_leaf = 10, # minimum příkladů v listu stromu (aby se zabránilo přeučení)
        max_features = "log2", # maximální počet vlastností, které se mají použít při hledání nejlepšího rozdělení
        max_depth=max_depth, # maximální hloubka stromu
        class_weight="balanced_subsample", # váha tříd (vyvážení dat)
        random_state=42
    )

    model_RF = make_pipeline(
        StandardScaler(),
        # dělá 50D prostor, kde jsou vzdálenosti mezi vzorky maximální
        PCA(n_components=50, random_state=42),
        RF,
    )
    model_RF.fit(X_tr, y_tr)
    # uloží model na disk, aby se nemusel trénovat znovu
    joblib.dump(model_RF,"model_RF.joblib")
    print("Random Forest model saved to disk as 'model_RF.joblib'.")
    return model_RF

def evaluate_model(X_te, y_te, model_RF):
    X_te = flatten(X_te)
    y_prob = model_RF.predict_proba(X_te)[:, 1] # vrací pravděpodobnost, že vzorek patří do třídy 1 (B)
    # vrací metriky použité pro vyhodnocení modelu v MNIST článku: AUC a ACC
    # roc_ouc_score je metrika, která měří schopnost modelu rozlišovat mezi třídami (0 a 1)
    # ACC je přesnost modelu, tj. kolik procent vzorků bylo správně klasifikováno
    return roc_auc_score(y_te, y_prob), model_RF.score(X_te, y_te)