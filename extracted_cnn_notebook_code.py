import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np

# --- Cell Separator ---

(X_train, y_train), (X_test,y_test) = datasets.cifar10.load_data()
X_train.shape

# --- Cell Separator ---

X_test.shape

# --- Cell Separator ---

y_train.shape

# --- Cell Separator ---

y_train[:5]

# --- Cell Separator ---

y_train = y_train.reshape(-1,)
y_train[:5]

# --- Cell Separator ---

y_test = y_test.reshape(-1,)

# --- Cell Separator ---

classes = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

# --- Cell Separator ---

def plot_sample(X, y, index):
    plt.figure(figsize = (15,2))
    plt.imshow(X[index])
    plt.xlabel(classes[y[index]])

# --- Cell Separator ---

plot_sample(X_train, y_train, 0)

# --- Cell Separator ---

plot_sample(X_train, y_train, 1)


# --- Cell Separator ---

X_train=X_train/255.0
X_test=X_test/255.0

# --- Cell Separator ---

ann = models.Sequential([
        layers.Flatten(input_shape=(32,32,3)),
        layers.Dense(3000, activation='relu'),
        layers.Dense(1000, activation='relu'),
        layers.Dense(10, activation='softmax')    
    ])

ann.compile(optimizer='SGD',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

ann.fit(X_train, y_train, epochs=5)

# --- Cell Separator ---

cnn = models.Sequential([
    layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# --- Cell Separator ---

cnn.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# --- Cell Separator ---

cnn.evaluate(X_test,y_test)

# --- Cell Separator ---

y_pred = cnn.predict(X_test)
y_pred[:5]

# --- Cell Separator ---

y_classes = [np.argmax(element) for element in y_pred]
y_classes[:5]