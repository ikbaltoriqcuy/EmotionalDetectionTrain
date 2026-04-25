# ================================
# 1. IMPORT
# ================================
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os
import zipfile

# ================================
# 2. DOWNLOAD DATASET (MANUAL)
# ================================
# NOTE:
# Download dulu dataset dari Kaggle:
# https://www.kaggle.com/datasets/msambare/fer2013
# lalu taruh di folder yang sama

if not os.path.exists("train"):
    print("Extracting dataset...")
    with zipfile.ZipFile("fer2013.zip", 'r') as zip_ref:
        zip_ref.extractall()

# ================================
# 3. DATA GENERATOR
# ================================
train_dir = "train"
test_dir = "test"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

test_datagen = ImageDataGenerator(rescale=1./255)

EMOTION_CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise']

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48,48),
    batch_size=64,
    color_mode="grayscale",
    class_mode="categorical",
    classes=EMOTION_CLASSES
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(48,48),
    batch_size=64,
    color_mode="grayscale",
    class_mode="categorical",
    classes=EMOTION_CLASSES,
    shuffle=False
)

# ================================
# 4. BUILD MODEL
# ================================
model = Sequential()

# padding='same' menjaga spatial size agar tidak menyusut terlalu cepat
model.add(Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(48,48,1)))
model.add(BatchNormalization())
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), padding='same', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(2,2))

model.add(Conv2D(128, (3,3), padding='same', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(len(EMOTION_CLASSES), activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ================================
# 5. CALLBACKS
# ================================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-5
)

# ================================
# 6. TRAINING
# ================================
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=50,
    callbacks=[early_stop, reduce_lr]
)

# ================================
# 7. EVALUATION
# ================================
loss, acc = model.evaluate(test_data)
print(f"Test Accuracy: {acc*100:.2f}%")

# ================================
# 8. SAVE MODEL
# ================================
model.save("fer_model.keras")

# ================================
# 9. CONVERT TO TFLITE
# ================================
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("fer_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved!")

# ================================
# 10. PLOT RESULT
# ================================
plt.figure()
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title("Accuracy")
plt.savefig("accuracy.png")
plt.close()

plt.figure()
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title("Loss")
plt.savefig("loss.png")
plt.close()
