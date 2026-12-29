from keras import Input
from keras.layers import Conv2D, Concatenate, Dense, \
        BatchNormalization, Flatten, MaxPooling2D,\
        Dropout, Reshape
from keras.models import Model, Sequential
from keras.optimizers import Adam
from keras.regularizers import l2
from keras import ops

#
# Dua, N., Singh, S.N., Semwal, V.B. et al. 
# Inception inspired CNN-GRU hybrid network for human activity recognition. 
# Multimed Tools Appl 82, 5369–5403 (2023). https://doi.org/10.1007/s11042-021-11885-x
#
# Keras 3 port of models/sample/keras2/icg_net.py.
# Not guaranteed to reproduce the performance of the Keras 2 version.
# Conv2D with (1, k) kernels replaces TimeDistributed(Conv1D), which is very slow on Keras 3.
#

from keras.layers import GRU
def icg_net(x_shape,
           n_classes,
           out_loss, 
           out_activ, 
           learning_rate=0.01,
           regularization_rate=0.01,
           metrics=['accuracy']):

    _input_shape = x_shape[1:]

    inputs = Input(_input_shape)
    x = inputs
    x = ops.expand_dims(x, 3)

    x1 = Sequential([
        Conv2D(32, (1, 1), padding="same", activation="relu"),
        Dropout(0.3),
        Conv2D(8, (1, 1), padding="same", activation="relu")
    ])(x)
    x2 = Sequential([
        Conv2D(64, (1, 3), padding="same", activation="relu"),
        Dropout(0.3),
        Conv2D(16, (1, 1), padding="same", activation="relu"),
    ])(x)
    x3 = Sequential([
        Conv2D(64, (1, 5), padding="same", activation="relu"),
        Dropout(0.3),
        Conv2D(16, (1, 1), padding="same", activation="relu"),
    ])(x)
    x4 = Sequential([
        Conv2D(64, (1, 11), padding="same", activation="relu"), 
        Dropout(0.3),
        Conv2D(16, (1, 1), padding="same", activation="relu"),
    ])(x)
    x = Concatenate()([x1, x2, x3, x4])
    x = MaxPooling2D((1, 2))(x)
    x = Reshape((x.shape[1], -1))(x)
    x = GRU(32, return_sequences=True)(x)
    x = Dropout(0.3)(x)
    x = GRU(16, return_sequences=True)(x)
    x = Flatten()(x)
    x = Dense(64)(x)
    x = BatchNormalization()(x)
    x = Dense(n_classes, activation=out_activ, kernel_regularizer=l2(regularization_rate))(x)

    m = Model(inputs, x)

    m.compile(loss=out_loss,
              optimizer=Adam(learning_rate=learning_rate, amsgrad=True),
              weighted_metrics=metrics)

    return m


def get_config(dataset, lr_magnif=1):
    # based on the original article
    return {'learning_rate': 0.001 * lr_magnif, 'regularization_rate': None}


def gen_model(input_shape, n_classes, out_loss, out_activ, metrics, config):
    return icg_net(input_shape, n_classes, out_loss, out_activ, metrics=metrics, **config)


def gen_preconfiged_model(input_shape, n_classes, out_loss, out_activ, dataset, metrics=['accuracy'], lr_magnif=1):
    config = get_config(dataset, lr_magnif)
    return gen_model(input_shape, n_classes, out_loss, out_activ, metrics, config), config


def get_optim_config(dataset, trial, lr_magnif=1):
    raise NotImplementedError("No config for optimization")


def get_dnn_framework_name():
    return 'tensorflow'
