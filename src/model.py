import tensorflow as tf

# Cria e compila um modelo de Transfer Learning (MobileNetV2).
def create_model(num_classes, img_size = (224, 224)):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape = img_size + (3,),
        include_top = False,
        weights = "imagenet"
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation = "softmax")
    ])

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate = 0.0001),
        loss = "categorical_crossentropy",
        metrics = ["accuracy"]
    )

    return model
