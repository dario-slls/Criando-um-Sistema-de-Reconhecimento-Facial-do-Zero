import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Faz predição em uma imagem usando modelo treinado.
def predict_image(img_path, model_path = "runs/models/best_model.h5", img_size = (224, 224)):
    model = tf.keras.models.load_model(model_path)

    img = image.load_img(img_path, target_size = img_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis = 0) / 255.0

    predictions = model.predict(img_array)
    class_index = np.argmax(predictions[0])

    return class_index, predictions[0]
