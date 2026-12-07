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
from sklearn.utils import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import plot_model


def extract_features(X):
    """
    Funkce která extrahuje vlastnosti (tvar a texturu) z obrázku
    """
    print("Extracting features from images...")

    features = []
    radius = 3
    n_points = 8 * radius  # 24 sousedních bodů pro LBP

    for img in X:
        # hog zachycuje hrany
        hog_feat = hog(
            img,
            orientations=9, # v každé buňce roztřídí hrany na 9 směrů
            pixels_per_cell=(16, 16), # rozdělí obrázek na buňky 16x16 pixelů
            cells_per_block=(2, 2), # bloky 2x2 buněk, aby se zachytil kontext
            feature_vector=True, # vrátí vektor příznaků místo 2D pole
        )
        # lbp zachycuje texturu
        # radius je vzdálenost od středu pixelu, n_points je počet px, s kterými se porovnává středový pixel
        lbp = local_binary_pattern(img, P=n_points, R=radius, method="uniform")
        # Převedeme mapu textur na normalizovaný histogram (26 hodnot)
        lbp_hist, _ = np.histogram( 
            lbp.ravel(), # převede 2D pole na 1D vektor
            bins=np.arange(0, n_points + 3), # zařadí každý pixel do jednoho z 26 binů (0-25)
            range=(0, n_points + 2), # zajistí že hodnoty budou konzistentní napříč obrázky
            density=True,
        ) # _ zahazuje hranice přihrádek
        # spojíme oba vektory za sebe (1764 + 26 = 1790 příznaků na snímek)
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
        n_jobs = -1 # využije všechny dostupné jádra procesoru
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
        AUC, ACC = evaluate_RF(X_te, y_te, model_RF)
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

def evaluate_RF(X_te, y_te, model_RF): 
    X_te_feat = extract_features(X_te)

    y_prob = model_RF.predict_proba(X_te_feat)[:, 1] # vrací pravděpodobnost, že vzorek patří do třídy 1 (B)
    # vrací metriky použité pro vyhodnocení modelu v MNIST článku: AUC a ACC
    # roc_ouc_score je metrika, která měří schopnost modelu rozlišovat mezi třídami (0 a 1)
    # ACC je přesnost modelu, tj. kolik procent vzorků bylo správně klasifikováno
    return roc_auc_score(y_te, y_prob), model_RF.score(X_te_feat, y_te)

def CNN(X_tr, y_tr):
    # pokud model existuje, načte ho z disku, jinak ho natrénuje
    if Path("model_CNN.keras").exists():
        print("Loading CNN model from disk...")
        model_CNN = load_model("model_CNN.keras")
    else:
        model_CNN = train_CNN(X_tr, y_tr)

    return model_CNN


def train_CNN(X_tr, y_tr):
    """
    Funkce která trénuje model konvoluční neuronové sítě a uloží ho na disk
    """
    print("Training CNN...")
    model_CNN = models.Sequential([
        layers.Input(shape=(128, 128, 1)),
        layers.RandomFlip("horizontal"), #pomáhá proti přeučení a u testování se nevolá
        layers.RandomRotation(0.05),    # tak stejně
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model_CNN.compile(optimizer='adam',
                      loss='binary_crossentropy',
                      metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

    early_stop = EarlyStopping(monitor='val_loss',
                                patience=5,
                                restore_best_weights=True)
    # stopne učení, aby nedocházelo k přeučení(parametr stopováni
    # je validation loss a po 5 nezlepšení se stopne)
    model_CNN.fit(X_tr, y_tr, epochs=50, validation_split=0.2, callbacks=[early_stop])

    model_CNN.save("model_CNN.keras") # ukládání přes keras knihovnu
    print("CNN model saved to disk as 'model_CNN.keras'.")

    return model_CNN

def evaluate_CNN(X_te, y_te, model_CNN, threshold=0.5):
    y_prob = model_CNN.predict(X_te).ravel()       # pravděpodobnosti třídy 1 (B)
    y_pred = (y_prob > threshold).astype(int)      # převod na třídy 0/1
    AUC = roc_auc_score(y_te, y_prob)
    ACC = accuracy_score(y_te, y_pred)  # vrací accuracy
    return AUC, ACC

def normalize_data(X_tr,X_te):
    """Funkce normalizující data do modelu CNN"""
    # Normalizace a reshaping dat
    X_tr, X_te = X_tr / 255.0, X_te / 255.0
    X_tr = X_tr.reshape(-1, 128, 128, 1) # vytvoří tenzor (60000,128,128,1) 4. řádu
    X_te = X_te.reshape(-1, 128, 128, 1)
    return X_tr, X_te

def better_CNN(X_tr, y_tr):
    # pokud model existuje, načte ho z disku, jinak ho natrénuje
    
    if Path("model_better_CNN.keras").exists():
        print("Loading better CNN model from disk...")
        model_CNN = load_model("model_better_CNN.keras")
    else:
        model_CNN = train_better_CNN(X_tr, y_tr)
    
    #model_CNN = train_better_CNN(X_tr, y_tr)
    return model_CNN

def train_better_CNN(X_tr, y_tr):
    """
    Funkce která trénuje LEPŠÍ model konvoluční neuronové sítě a uloží ho na disk
    """
    print("Training better CNN...")
    weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_tr), y=y_tr)
    class_weights = {0: weights[0], 1: weights[1]}
    
    model_CNN = models.Sequential([
        layers.Input(shape=(128, 128, 1)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),  # přidání náhodného zoomu pro lepší generalizaci
        layers.Conv2D(32, (5, 5), padding='same', activation='relu'),   # přidán padding='same' pro zachování rozměrů
        layers.MaxPooling2D((2, 2)),                                    # zvětšena maska, protože větší = lepší VŽDY!!!!
        layers.Conv2D(64, (5, 5), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (5, 5), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.GlobalMaxPooling2D(),
        layers.Dropout(0.2),  # dropout pro snížení přeučení
        layers.Dense(64, activation="relu"),
        
        layers.Dense(1, activation='sigmoid')
    ])
    model_CNN.compile(optimizer='adam',
                      loss='binary_crossentropy',
                      metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
                      )

    early_stop = EarlyStopping(monitor='val_loss',
                                patience=10,
                                restore_best_weights=True)
    # stopne učení, aby nedocházelo k přeučení(parametr stopováni
    # je validation loss a po 10 nezlepšení se stopne)
    model_CNN.fit(X_tr, y_tr, 
                  epochs=50, 
                  validation_split=0.2, 
                  batch_size=32, 
                  callbacks=[early_stop], 
                  class_weight=class_weights
                )

    model_CNN.save("model_better_CNN.keras") # ukládání přes keras knihovnu
    print("Better CNN model saved to disk as 'model_better_CNN.keras'.")

    return model_CNN