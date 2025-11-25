import tensorflow as tf
from tensorflow.keras import layers, models, Input, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import warnings

# 1. Завантаження моделі
# Ніяких додаткових параметрів не треба, Keras зберігає архітектуру всередині файлу
model = tf.keras.models.load_model('inception_v3_best.h5')

print("Модель завантажено!")
DATASET_PATH = './PetImages'
IMG_SIZE = 299  # Стандарт InceptionV3
BATCH_SIZE = 32

# --- 2. ГЕНЕРАТОР ДАНИХ ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

validation_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

print("Розрахунок метрик...")
validation_generator.reset()

# Отримуємо список прогнозів: [main_predictions, aux_predictions]
raw_predictions = model.predict(validation_generator, steps=len(validation_generator))

# Беремо тільки перший елемент списку (Main Output)
Y_pred_main = raw_predictions[0]

y_pred = np.where(Y_pred_main > 0.5, 1, 0).flatten()

# Отримуємо істинні мітки
# Оскільки ми використовували shuffle=False у validation_generator,
# класи йдуть у правильному порядку.
y_true = validation_generator.classes[:len(y_pred)]

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)

print("\nClassification Report (Accuracy, Precision, Recall, F1):")
print(classification_report(y_true, y_pred, target_names=['Cat', 'Dog']))

# 2. Функція для передбачення
def predict_image(image_path):
    img_size = 299  # Такий самий, як при навчанні

    # Завантаження та обробка картинки
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(img_size, img_size))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Додаємо dimension batch: (1, 299, 299, 3)
    img_array /= 255.0  # Нормалізація

    # Отримання прогнозу
    predictions = model.predict(img_array)

    # УВАГА: Оскільки у нас є Auxiliary Classifier, model.predict поверне СПИСОК.
    # predictions[0] - це головний вихід (Main Output)
    # predictions[1] - це допоміжний вихід (Aux Output)

    main_pred = predictions[0][0][0]  # Беремо значення з головного виходу

    if main_pred > 0.5:
        plt.title("Собака")
    else:
        plt.title("Кіт")

    plt.imshow(img)
    plt.axis('off')
    plt.show()

# 3. Виклик (поміняйте на шлях до вашого фото)
predict_image('./Cat83.jpg')