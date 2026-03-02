import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
import tensorflow as tf
import keras

# TensorFlow/Keras est utilisé ici pour une base de deep learning rapide.

digits = load_digits()
X,y = digits.data, digits.target

# Architecture:
# - entrée: pixels bruts (64)
# - couches cachées: ReLU
# - sortie: softmax sur 10 classes
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(X.shape[1],)),  
    keras.layers.Dense(32, activation='relu'),  
    keras.layers.Dense(10, activation='softmax')
])


# Compilation du modèle
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Entrainment du model avec train/validation split
history = model.fit(X, y, epochs=5, validation_split=0.2)

# Récupération des courbes de loss
train_loss = history.history['loss']
val_loss = history.history['val_loss']

# Visualisation de la convergence (loss vs espochs)
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(train_loss) + 1), train_loss, label='Training Loss', marker='o')
plt.plot(range(1, len(val_loss) + 1), val_loss, label='Validation Loss', marker='s')
plt.xlabel("Epochs")
plt.yscale("log")  # Échelle logarithmique pour mieux lire la décroissance
plt.ylabel("Loss")
plt.title("Loss vs Epochs")
plt.legend()
plt.grid()
plt.show()

# Sauvegarde du modèle entraîné
model.save("digit_classifier_model_5.keras")  # Format natif Keras

# Piste d'amélioration:
# intégrer un prétraitement plus riche (PCA/features métier)
# puis comparer les performances avec le pipeline classique.