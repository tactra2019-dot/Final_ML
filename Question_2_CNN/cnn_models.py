import tensorflow as tf

from Question_2_CNN.download_dataset import CLASSES


def augmentation(config, seed):
    p = config["augmentation"]
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(p["rotation"], fill_mode="reflect", seed=seed + 1),
        layers.RandomZoom(p["zoom"], fill_mode="reflect", seed=seed + 2),
        layers.RandomTranslation(p["translation"], p["translation"], fill_mode="reflect", seed=seed + 3),
        layers.RandomContrast(p["contrast"], value_range=(0, 255), seed=seed + 4),
    ], name="training_augmentation")


def cnn(config, architecture, seed, augment=False):
    if architecture not in {"basic", "deep", "regularized"}:
        raise ValueError(f"Unknown CNN architecture {architecture}")
    layers = tf.keras.layers
    size = config["image_size"]
    model_layers = [layers.Input((size, size, 3), dtype="uint8")]
    if augment:
        model_layers.append(augmentation(config, seed))
    model_layers.append(layers.Rescaling(1 / 255))
    filters = [32, 64] if architecture == "basic" else [32, 64, 128]
    for index, channels in enumerate(filters):
        model_layers.append(layers.Conv2D(channels, 3, padding="same",
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 10 + index),
            use_bias=architecture != "regularized"))
        if architecture == "regularized":
            model_layers.append(layers.BatchNormalization())
        model_layers.extend([layers.ReLU(), layers.MaxPooling2D()])
    model_layers.append(layers.Flatten() if architecture == "basic" else layers.GlobalAveragePooling2D())
    model_layers.append(layers.Dense(128, activation="relu",
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 20)))
    if architecture == "regularized":
        model_layers.append(layers.Dropout(config["cnn_dropout"], seed=seed + 21))
    model_layers.append(layers.Dense(len(CLASSES), activation="softmax",
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 22)))
    model = tf.keras.Sequential(model_layers, name=f"trashnet_{architecture}")
    model.compile(optimizer=tf.keras.optimizers.Adam(
        learning_rate=config["cnn_learning_rate"], beta_1=0.9, beta_2=0.999, epsilon=1e-7),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    return model
