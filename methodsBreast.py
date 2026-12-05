from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from itertools import product
import joblib
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern


def extract_features(X):
    """
    Nahrazuje flatten(): z 2D obrázků (N, 128, 128) vytáhne prostorové příznaky HOG + LBP.
    """
    print("Extracting features from images...")

    features = []
    radius = 3
    n_points = 8 * radius  # 24 sousedních bodů pro LBP

    for img in X:
        # Pojistka, kdyby měl obrázek tvar (128, 128, 1) místo (128, 128)
        img_2d = img.squeeze()

        # 1. HOG: zachytí obrysy a tvary léze ve 2D
        hog_feat = hog(
            img_2d,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            feature_vector=True,
        )

        # 2. LBP: zachytí zrnitost a texturu tkáně (klíčové pro ultrazvuk)
        lbp = local_binary_pattern(img_2d, P=n_points, R=radius, method="uniform")
        # Převedeme mapu textur na normalizovaný histogram (26 hodnot)
        lbp_hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, n_points + 3),
            range=(0, n_points + 2),
            density=True,
        )

        # Spojíme oba vektory za sebe (1764 + 26 = 1790 příznaků na snímek)
        features.append(np.concatenate([hog_feat, lbp_hist]))

    return np.array(features)

def RandomForest(X_tr, y_tr, max_depth, n_estimators, min_samples_leaf, max_features):
    """
    Funkce která volá model Random Forest
    """
    # pokud model s parametry existuje, načte ho z disku, jinak ho natrénuje
    model_RF = joblib.load("model_RF.joblib")
    if Path("model_RF.joblib").exists() and \
        model_RF.named_steps['randomforestclassifier'].max_depth == max_depth and \
        model_RF.named_steps['randomforestclassifier'].n_estimators == n_estimators and \
        model_RF.named_steps['randomforestclassifier'].min_samples_leaf == min_samples_leaf and \
        model_RF.named_steps['randomforestclassifier'].max_features == max_features:
        print("Loading Random Forest model from disk...")
        
    else:
        model_RF = train_RF(X_tr, y_tr, 
                            max_depth=max_depth, 
                            n_estimators=n_estimators, 
                            min_samples_leaf=min_samples_leaf, 
                            max_features=max_features)
        # uloží model na disk, aby se nemusel trénovat znovu
        joblib.dump(model_RF,"model_RF.joblib")
        print("Random Forest model saved to disk as 'model_RF.joblib'.")


    return model_RF

def train_RF(X_tr, y_tr, max_depth, n_estimators, min_samples_leaf, max_features):
    """
    Funkce která trénuje model Random Forest
    """
    print(f"Training Random Forest with max_depth={max_depth}, \
n_estimators={n_estimators}, \
min_samples_leaf={min_samples_leaf}, \
max_features={max_features}...")
    
    if Path("training_features.joblib").exists():
        X_tr_feat = joblib.load("training_features.joblib")
    else:
        X_tr_feat = extract_features(X_tr)
        joblib.dump(X_tr_feat, "training_features.joblib")

    RF = RandomForestClassifier(
        n_estimators=n_estimators, # počet stromů v lese!!!
        min_samples_leaf = min_samples_leaf, # minimum příkladů v listu stromu (aby se zabránilo přeučení)
        max_features = max_features, # maximální počet vlastností, které se mají použít při hledání nejlepšího rozdělení
        max_depth=max_depth, # maximální hloubka stromu
        class_weight="balanced_subsample", # váha tříd (vyvážení dat)
        random_state=42,
        n_jobs = -1
    )

    model_RF = make_pipeline(
        StandardScaler(),
        RF,
    )
    model_RF.fit(X_tr_feat, y_tr)
    return model_RF

def RF_best_params(X_tr, y_tr, X_te, y_te):
    """
    Funkce která zjišťuje nejlepší parametry pro Random Forest
    """
    max_depths = [5, 10, 15, 20, 30]
    n_estimators = [50, 100, 200, 300]
    min_samples_leafs = [1, 5, 10, 20]
    max_features = ["sqrt", "log2", 0.5, 1.0]
    results = []
    for max_depth, n_estimator, min_samples_leaf, max_feature in product(max_depths, 
                                                                         n_estimators, 
                                                                         min_samples_leafs, 
                                                                         max_features):
        model_RF = train_RF(X_tr, y_tr, 
                            max_depth=max_depth, 
                            n_estimators=n_estimator, 
                            min_samples_leaf=min_samples_leaf, 
                            max_features=max_feature)
        AUC, ACC = evaluate_model(X_te, y_te, model_RF)
        print(f"Random Forest - AUC: {AUC * 100:.2f}%, ACC: {ACC * 100:.2f}%")
        results.append({
            "max_depth": max_depth,
            "n_estimators": n_estimator,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_feature,
            "AUC": AUC,
            "ACC": ACC,
        })
    
        results.sort(key=lambda x: x["AUC"], reverse=False)
    
    print("\nResults (sorted by AUC):")
    for r in results:
        print(
            f"max_depth={r['max_depth']}, n_estimators={r['n_estimators']}, "
            f"min_samples_leaf={r['min_samples_leaf']}, max_features={r['max_features']}, "
            f"AUC={r['AUC']:.4f}, ACC={r['ACC']:.4f}"
        )

def plot_tree_from_forest(model_RF):
    """
    Funkce která vykreslí první strom z Random Forest
    """
    # 1. Získá Random Forest model z pipeline a vybere první strom
    RF = model_RF.named_steps['randomforestclassifier']
    tree = RF.estimators_[0]

    # 2. Vytvoří popisky pro všech 1790 příznaků (1764 HOG + 26 LBP)
    feature_names = [f"HOG_{i}" for i in range(1764)] + [f"LBP_{i}" for i in range(26)]

    # 3. Vykreslí strom (max_depth=3 zajistí, že půjde přečíst)
    plt.figure(figsize=(20, 10))
    plot_tree(
        tree,
        feature_names=feature_names,
        class_names=["Malignant", "Benign"],
        filled=True,
        max_depth=3,
    )
    plt.show()

def evaluate_model(X_te, y_te, model_RF): 
    if Path("test_features.joblib").exists():
        X_te_feat = joblib.load("test_features.joblib")
    else:
        X_te_feat = extract_features(X_te)
        joblib.dump(X_te_feat, "test_features.joblib")

    y_prob = model_RF.predict_proba(X_te_feat)[:, 1] # vrací pravděpodobnost, že vzorek patří do třídy 1 (B)
    # vrací metriky použité pro vyhodnocení modelu v MNIST článku: AUC a ACC
    # roc_ouc_score je metrika, která měří schopnost modelu rozlišovat mezi třídami (0 a 1)
    # ACC je přesnost modelu, tj. kolik procent vzorků bylo správně klasifikováno
    return roc_auc_score(y_te, y_prob), model_RF.score(X_te_feat, y_te)