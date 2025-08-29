import tensorflow as tf

# Carrega datasets de treino e validação a partir de diretórios organizados por classe.
def load_datasets(data_dir = "dataset/images", img_size = (224, 224), batch_size = 32):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/train",
        image_size = img_size,
        batch_size = batch_size,
        label_mode = "categorical"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/val",
        image_size = img_size,
        batch_size = batch_size,
        label_mode = "categorical"
    )

    normalization_layer = tf.keras.layers.Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

    return train_ds, val_ds, train_ds.class_names
