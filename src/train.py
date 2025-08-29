import os
import tensorflow as tf

# Treina o modelo com os datasets fornecidos e salva o melhor checkpoint.
def train_model(model, train_ds, val_ds, epochs = 10, save_dir = "runs/models"):
    os.makedirs(save_dir, exist_ok = True)

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        f"{save_dir}/best_model.h5",
        save_best_only = True
    )
    earlystop_cb = tf.keras.callbacks.EarlyStopping(
        patience = 3,
        restore_best_weights = True
    )

    history = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs = epochs,
        callbacks = [checkpoint_cb, earlystop_cb]
    )

    model.save(f"{save_dir}/final_model.h5")
    return history
