import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, KFold
from sklearn.multiclass import  OneVsOneClassifier,OneVsRestClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt
# Load processed feature matrix and labels
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from skimage.filters import sobel
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
import seaborn as sns


# Chargement du dataset brut
digits = load_digits()
X,y = digits.data, digits.target
#####
# En apprentissage supervisé, l'entraînement et l'évaluation doivent être séparés.


##########################################
## Train/test split and distributions
##########################################


# Découpage train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=40)


# Résumé des dimensions
print("Taille du X_train :", X_train.shape)
print("Taille du X_test :", X_test.shape)
print("Taille du y_train :", y_train.shape)
print("Taille du y_test :", y_test.shape)

# Visualisation des distributions de classes (global / train / test)
unique, counts_y = np.unique(y, return_counts=True)
_, counts_train = np.unique(y_train, return_counts=True)
_, counts_test = np.unique(y_test, return_counts=True)

bar_width = 0.3
x_positions = np.arange(len(unique))

plt.figure(figsize=(10, 6))
plt.bar(x_positions - bar_width, counts_y, width=bar_width, color='skyblue', edgecolor='black', label="Total")
plt.bar(x_positions, counts_train, width=bar_width, color='salmon', edgecolor='black', label="Train Set")
plt.bar(x_positions + bar_width, counts_test, width=bar_width, color='lightgreen', edgecolor='black', label="Test Set")

plt.xlabel("Chiffres (0-9)")
plt.ylabel("Nombre d'occurrences")
plt.title("Comparaison des distributions après division")
plt.xticks(x_positions, unique)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)
#plt.show()


##########################################
## Prepare preprocessing pipeline
##########################################


from sklearn.base import BaseEstimator, TransformerMixin

# Features personnalisés

class EdgeInfoPreprocessing(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        n = X.shape[0]
        sobel_mean = np.zeros((n,1))
        for i in range(n):
            img = X[i].reshape(8, 8)
            sobel_img = sobel(img)
            sobel_mean[i] = np.mean(sobel_img)
        return sobel_mean

class ZonalInfoPreprocessing(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        n = X.shape[0]
        res = np.zeros((n, 3))
        for i in range(n):
            zone1 = np.mean(X[i, 0:24])
            zone2 = np.mean(X[i, 24:40])
            zone3 = np.mean(X[i, 40:64])
            res[i, :] = [zone1, zone2, zone3]
        return res

# On met toutes les features ensemle dans une union pour les calculer en une étape.
from sklearn.preprocessing import FunctionTransformer
all_features = FeatureUnion([
    ('pca', PCA(n_components=20)),
    ('zones', ZonalInfoPreprocessing()),
    ('sobel', EdgeInfoPreprocessing())
])

F = all_features.fit(X_train,y).transform(X_train)
# Vérification du nombre de features générées
print("Nb features computed: ", F.shape[1])

# Pipeline complet: prétraitement + modèle
# Cela garantit une chaîne reproductible entre entraînement et prédiction.

# Baseline: SVC linéaire
clf = Pipeline([
    ('scaler', MinMaxScaler()),
    ('features', all_features),
    ('postscale', StandardScaler()),
    ('svc', SVC(kernel='linear'))
])

##########################################
## Premier entraînement SVC
##########################################

# Entraînement du pipeline
clf.fit(X_train,y_train)
# Prédictions sur train et test
predict_train = clf.predict(X_train)
predict_test = clf.predict(X_test)

print("Accuracy of the SVC on the test set: ", sum(y_test==predict_test)/len(y_test))
print("Accuracy of the SVC on the train set: ", sum(y_train==predict_train)/len(y_train))

# Matrice de confusion
y_pred = clf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Prédictions")
plt.ylabel("Vérités")
plt.title("Matrice de confusion du modèle SVC")


##########################################
## Hyper parameter tuning and CV
##########################################
# Variante avec un noyau RBF
clf = Pipeline([
    ('scaler', MinMaxScaler()),
    ('features', all_features),
    ('postscale', StandardScaler()),
    ('svc', SVC(kernel='rbf'))
])
clf.fit(X_train, y_train)

# Grille de recherche pour les hyperparamètres
param_grid = {
    'features__pca__n_components' : [20, 25, 30],
    'svc__C'  : [0.1,1.0,10.0],
    'svc__gamma' : [0.01,0.05,0.1,0.25,0.5]
}
# Optimisation par validation croisée
grid_search = GridSearchCV(clf, param_grid = param_grid)
grid_search.fit(X_train, y_train)

print(" K-Fold Cross-Validation Results:")
print(f"- Best Cross-validation score: {grid_search.best_score_}")
print(f"- Best parameters found: {grid_search.best_estimator_}")

##########################################
## OvO and OvR
##########################################
# Comparaison One-vs-One vs One-vs-Rest
# Analyse sur deux axes: temps d'exécution et précision


# Entraînement et évaluation OvO
ovo_svc = OneVsOneClassifier(SVC(kernel='rbf', C=10, gamma='scale'))
clf = Pipeline([
    ('scaler', MinMaxScaler()),  
    ('features', all_features),
    ('postscale', StandardScaler()),  
    ('ovo_svc', ovo_svc)
])
clf.fit(X_train, y_train)

print(" One-vs-One (OvO) Classification:")
print(f"- Test score: {clf.score(X_test, y_test)}")
print(f"- Number of classifiers trained: {len(clf.named_steps['ovo_svc'].estimators_)}")
print("- Impact: Suitable for small datasets but increases complexity.")

print("\n Question: How does OvO compare to OvR in execution time?")
print("Try timing both methods and analyzing efficiency.\n")
###################
# Classification One-vs-Rest (OvR)
###################

ovr_svc = OneVsRestClassifier(SVC(kernel='rbf', C=10, gamma=0.05))
clf = Pipeline([
    ('scaler', MinMaxScaler()),  
    ('features', all_features),
    ('postscale', StandardScaler()),  
    ('ovr_svc', ovr_svc)
])
clf.fit(X_train, y_train)

# Entraînement et évaluation OvR
print(" One-vs-Rest (OvR) Classification:")
print(f"- Test score: {clf.score(X_test, y_test)}")
print(f"- Number of classifiers trained: {len(clf.named_steps['ovr_svc'].estimators_)}")
print("- Impact: Better for large datasets but less optimal for highly imbalanced data.")

