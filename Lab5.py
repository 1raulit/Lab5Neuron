import tensorflow as tf
from tensorflow.keras import layers, models, Input, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import warnings

# Налаштування
warnings.filterwarnings("ignore")
DATASET_PATH = './PetImages'
IMG_SIZE = 299  # Стандарт InceptionV3
BATCH_SIZE = 32
EPOCHS = 15


# --- 1. ОЧИСТКА ДАНИХ ---
def clean_dataset(folder_path):

    for class_subset in ["Cat", "Dog"]:
        class_folder = os.path.join(folder_path, class_subset)
        if not os.path.exists(class_folder): continue

        for filename in os.listdir(class_folder):
            file_path = os.path.join(class_folder, filename)
            try:
                with Image.open(file_path) as img:
                    img.verify()  # Перевірка структури файлу
                    if img.format not in ['JPEG', 'PNG']:
                        raise IOError("Wrong format")
            except (IOError, SyntaxError):
                os.remove(file_path)  # Видаляємо биті файли


clean_dataset(DATASET_PATH)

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

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# --- 3. РЕАЛІЗАЦІЯ INCEPTION V3 ПОШАРОВО ---

def conv2d_bn(x, filters, num_row, num_col, padding='same', strides=(1, 1), name=None):
    """
    Допоміжна функція: Згортка -> Нормалізація -> ReLU
    """
    x = layers.Conv2D(
        filters, (num_row, num_col),
        strides=strides,
        padding=padding,
        use_bias=False,
        name=name)(x)
    x = layers.BatchNormalization(axis=3, scale=False)(x)
    x = layers.Activation('relu')(x)
    return x


def inception_aux_block(x, classes=1, name='aux_output'):
    """
    Допоміжний класифікатор (Auxiliary Classifier).
    Підключається до виходу шару mixed7.
    """
    # 1. Average Pooling 5x5, stride 3
    # Примітка: padding='valid' зменшує розмірність
    x = layers.AveragePooling2D((5, 5), strides=3, padding='valid')(x)

    # 2. Conv 1x1 + BN + ReLU (128 фільтрів)
    x = conv2d_bn(x, 128, 1, 1, padding='same')  # 1x1 conv

    # 3. Flatten + Dense (1024) + ReLU
    x = layers.Flatten()(x)
    x = layers.Dense(1024, activation='relu')(x)

    # 4. Dropout 70% (0.7)
    x = layers.Dropout(0.7)(x)

    # 5. Вихідний шар (Sigmoid для бінарної класифікації)
    x = layers.Dense(classes, activation='sigmoid', name=name)(x)
    return x

def InceptionV3_Architecture(input_shape=(299, 299, 3), classes=1):
    img_input = Input(shape=input_shape)

    # --- STEM (Вхідний блок) ---
    x = conv2d_bn(img_input, 32, 3, 3, strides=(2, 2), padding='valid')
    x = conv2d_bn(x, 32, 3, 3, padding='valid')
    x = conv2d_bn(x, 64, 3, 3)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2))(x)

    x = conv2d_bn(x, 80, 1, 1, padding='valid')
    x = conv2d_bn(x, 192, 3, 3, padding='valid')
    x = layers.MaxPooling2D((3, 3), strides=(2, 2))(x)

    # --- BLOCK A - 3 рази ---
    # Використовує факторизацію 5x5 у дві 3x3
    for i in range(3):
        branch1x1 = conv2d_bn(x, 64, 1, 1)

        branch5x5 = conv2d_bn(x, 48, 1, 1)
        branch5x5 = conv2d_bn(branch5x5, 64, 5, 5)

        branch3x3dbl = conv2d_bn(x, 64, 1, 1)
        branch3x3dbl = conv2d_bn(branch3x3dbl, 96, 3, 3)
        branch3x3dbl = conv2d_bn(branch3x3dbl, 96, 3, 3)

        branch_pool = layers.AveragePooling2D((3, 3), strides=(1, 1), padding='same')(x)
        branch_pool = conv2d_bn(branch_pool, 32 + 32*i if i > 0 else 32, 1, 1)

        branch_pool = conv2d_bn(branch_pool, 64, 1, 1)

        x = layers.concatenate([branch1x1, branch5x5, branch3x3dbl, branch_pool], axis=3, name=f'mixed{i}')

    # --- REDUCTION A ---
    # Зменшення розмірності сітки (Grid Reduction)
    branch3x3 = conv2d_bn(x, 384, 3, 3, strides=(2, 2), padding='valid')

    branch3x3dbl = conv2d_bn(x, 64, 1, 1)
    branch3x3dbl = conv2d_bn(branch3x3dbl, 96, 3, 3)
    branch3x3dbl = conv2d_bn(branch3x3dbl, 96, 3, 3, strides=(2, 2), padding='valid')

    branch_pool = layers.MaxPooling2D((3, 3), strides=(2, 2))(x)
    x = layers.concatenate([branch3x3, branch3x3dbl, branch_pool], axis=3, name='mixed3')

    # --- BLOCK B - 4 рази ---
    # Використовує асиметричні фільтри 1x7 та 7x1
    for i in range(4):
        branch1x1 = conv2d_bn(x, 192, 1, 1)

        branch7x7 = conv2d_bn(x, 128, 1, 1)
        branch7x7 = conv2d_bn(branch7x7, 128, 1, 7)
        branch7x7 = conv2d_bn(branch7x7, 192, 7, 1)

        branch7x7dbl = conv2d_bn(x, 128, 1, 1)
        branch7x7dbl = conv2d_bn(branch7x7dbl, 128, 7, 1)
        branch7x7dbl = conv2d_bn(branch7x7dbl, 128, 1, 7)
        branch7x7dbl = conv2d_bn(branch7x7dbl, 128, 7, 1)
        branch7x7dbl = conv2d_bn(branch7x7dbl, 192, 1, 7)

        branch_pool = layers.AveragePooling2D((3, 3), strides=(1, 1), padding='same')(x)
        branch_pool = conv2d_bn(branch_pool, 192, 1, 1)

        x = layers.concatenate([branch1x1, branch7x7, branch7x7dbl, branch_pool], axis=3, name=f'mixed{4+i}')

    aux_output = inception_aux_block(x, classes=classes, name='aux_output')

    # --- REDUCTION B ---
    branch3x3 = conv2d_bn(x, 192, 1, 1)
    branch3x3 = conv2d_bn(branch3x3, 320, 3, 3, strides=(2, 2), padding='valid')

    branch7x7x3 = conv2d_bn(x, 192, 1, 1)
    branch7x7x3 = conv2d_bn(branch7x7x3, 192, 1, 7)
    branch7x7x3 = conv2d_bn(branch7x7x3, 192, 7, 1)
    branch7x7x3 = conv2d_bn(branch7x7x3, 192, 3, 3, strides=(2, 2), padding='valid')

    branch_pool = layers.MaxPooling2D((3, 3), strides=(2, 2))(x)
    x = layers.concatenate([branch3x3, branch7x7x3, branch_pool], axis=3, name='mixed8')

    # --- BLOCK C - 2 рази ---
    # Розширення фільтрів (висока розмірність)
    for i in range(2):
        branch1x1 = conv2d_bn(x, 320, 1, 1)

        branch3x3 = conv2d_bn(x, 384, 1, 1)
        branch3x3_1 = conv2d_bn(branch3x3, 384, 1, 3)
        branch3x3_2 = conv2d_bn(branch3x3, 384, 3, 1)
        branch3x3 = layers.concatenate([branch3x3_1, branch3x3_2], axis=3)

        branch3x3dbl = conv2d_bn(x, 448, 1, 1)
        branch3x3dbl = conv2d_bn(branch3x3dbl, 384, 3, 3)
        branch3x3dbl_1 = conv2d_bn(branch3x3dbl, 384, 1, 3)
        branch3x3dbl_2 = conv2d_bn(branch3x3dbl, 384, 3, 1)
        branch3x3dbl = layers.concatenate([branch3x3dbl_1, branch3x3dbl_2], axis=3)

        branch_pool = layers.AveragePooling2D((3, 3), strides=(1, 1), padding='same')(x)
        branch_pool = conv2d_bn(branch_pool, 192, 1, 1)

        x = layers.concatenate([branch1x1, branch3x3, branch3x3dbl, branch_pool], axis=3, name=f'mixed{9+i}')

    # --- КЛАСИФІКАЦІЯ ---
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dense(2048, activation='relu')(x)
    x = layers.Dropout(0.2)(x) # Регуляризація

    # Вихідний шар: 1 нейрон для бінарної класифікації (Кіт чи Пес)
    main_output = layers.Dense(classes, activation='sigmoid', name='main_output')(x)

    model = models.Model(inputs=img_input, outputs=[main_output, aux_output], name='inception_v3_with_aux')
    return model

# Створення моделі
model = InceptionV3_Architecture(input_shape=(IMG_SIZE, IMG_SIZE, 3))
# model.summary() # Виведе дуже довгий список шарів

# --- 4. НАВЧАННЯ ТА ОЦІНКА ---
model.compile(
    optimizer=optimizers.RMSprop(learning_rate=0.0001),
    loss={
        'main_output': 'binary_crossentropy', # Помилка для головного виходу
        'aux_output': 'binary_crossentropy'   # Помилка для допоміжного
    },
    loss_weights={
        'main_output': 1.0, # Головний вихід важливіший
        'aux_output': 0.4   # Допоміжний має меншу вагу
    },
    metrics={
        'main_output': 'accuracy',
        'aux_output': 'accuracy'
    }
)

# Callbacks
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    'inception_v3_best.h5',
    monitor='val_main_output_accuracy',
    save_best_only=True,
    mode='max'
)
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)

def multi_output_generator(generator):
    """
    Обгортка для генератора.
    Повертає словник, де ключі відповідають іменам вихідних шарів моделі.
    """
    while True:
        x, y = next(generator)
        # Використовуємо словник замість списку!
        # Це найбезпечніший варіант для нових версій TensorFlow
        yield x, {'main_output': y, 'aux_output': y}

history = model.fit(
    multi_output_generator(train_generator), # <--- Використовуємо обгортку тут
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=multi_output_generator(validation_generator), # <--- І тут для валідації
    validation_steps=validation_generator.samples // BATCH_SIZE,
    callbacks=[checkpoint, early_stop] # Ваші колбеки
)

# --- 5. ЗВІТ ПО МЕТРИКАХ ---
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