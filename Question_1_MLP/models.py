import tensorflow as tf


def mlp(config, regularization="baseline"):
    layers = tf.keras.layers
    penalty = None
    if regularization == "l1":
        penalty = tf.keras.regularizers.L1(config["l1"])
    if regularization == "l2":
        penalty = tf.keras.regularizers.L2(config["l2"])
    model_layers = [layers.Input((784,))]
    for units in config["mlp_hidden"]:
        model_layers.append(layers.Dense(units, activation="relu", kernel_regularizer=penalty))
        if regularization == "dropout":
            model_layers.append(layers.Dropout(config["mlp_dropout"]))
    model_layers.append(layers.Dense(10, activation="softmax"))
    return tf.keras.Sequential(model_layers, name="mnist_mlp")


def compile_model(model, optimizer, settings):
    optimizers = {"sgd": tf.keras.optimizers.SGD, "momentum": tf.keras.optimizers.SGD,
                  "rmsprop": tf.keras.optimizers.RMSprop, "adam": tf.keras.optimizers.Adam}
    model.compile(optimizer=optimizers[optimizer](**settings), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"], jit_compile=False)
    return model
