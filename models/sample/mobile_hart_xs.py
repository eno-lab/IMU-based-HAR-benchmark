import keras
import numpy as np
from keras import Input, layers, ops
from keras.models import Model
from keras.optimizers import Adam

#
# Keras 3 port of models/sample/keras2/mobile_hart_xs (only the parts that MobileHART-XS uses).
# Not guaranteed to reproduce the performance of the Keras 2 version.
#


@keras.saving.register_keras_serializable(package='mobile_hart_xs')
class DropPath(layers.Layer):
    """Drops whole entries of the first axis."""

    def __init__(self, drop_prob=0.0, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob
        self.seed_generator = keras.random.SeedGenerator()

    def call(self, x, training=None):
        if not training:
            return x
        shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        keep_prob = 1 - self.drop_prob
        mask = ops.floor(keep_prob + keras.random.uniform(shape, dtype=x.dtype, seed=self.seed_generator))
        return x / keep_prob * mask

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), 'drop_prob': self.drop_prob}


@keras.saving.register_keras_serializable(package='mobile_hart_xs')
class SensorWiseMHA(layers.Layer):
    """Self-attention on the channels [start_index, stop_index)."""

    def __init__(self, key_dim, num_heads, start_index, stop_index, dropout_rate=0.0, drop_path_rate=0.0, **kwargs):
        super().__init__(**kwargs)
        self.key_dim = key_dim
        self.num_heads = num_heads
        self.start_index = start_index
        self.stop_index = stop_index
        self.dropout_rate = dropout_rate
        self.drop_path_rate = drop_path_rate
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout_rate)
        self.drop_path = DropPath(drop_path_rate)

    def build(self, input_shape):
        shape = (*input_shape[:-1], self.stop_index - self.start_index)
        self.mha.build(shape, shape)
        super().build(input_shape)

    def call(self, x, training=None):
        x = x[:, :, self.start_index:self.stop_index]
        return self.drop_path(self.mha(x, x, training=training), training=training)

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], self.stop_index - self.start_index)

    def get_config(self):
        return {**super().get_config(),
                'key_dim': self.key_dim,
                'num_heads': self.num_heads,
                'start_index': self.start_index,
                'stop_index': self.stop_index,
                'dropout_rate': self.dropout_rate,
                'drop_path_rate': self.drop_path_rate}


@keras.saving.register_keras_serializable(package='mobile_hart_xs')
class LiteFormer(layers.Layer):
    """Lightweight convolutions on the channels [start_index, stop_index), with one kernel per head."""

    def __init__(self, start_index, stop_index, kernel_size=16, num_heads=3, drop_path_rate=0.0, **kwargs):
        super().__init__(**kwargs)
        self.start_index = start_index
        self.stop_index = stop_index
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.drop_path_rate = drop_path_rate
        self.drop_path = DropPath(drop_path_rate)

    def build(self, input_shape):
        self.kernels = [self.add_weight(shape=(self.kernel_size, 1, 1), initializer='glorot_uniform', name=f'kernel_{i}')
                        for i in range(self.num_heads)]
        super().build(input_shape)

    def call(self, x, training=None):
        x = x[:, :, self.start_index:self.stop_index]
        n_steps, n_channels = x.shape[1:]
        # The Keras 2 version reshapes without transposing, too
        x = ops.reshape(x, (-1, self.num_heads, n_steps))
        if training:
            # The weights themselves are normalized at each training step, as in the Keras 2 version
            for kernel in self.kernels:
                kernel.assign(ops.softmax(kernel, axis=0))
        x = ops.stack([ops.conv(x[:, i, :, None], kernel, padding='same', data_format='channels_last')
                       for i, kernel in enumerate(self.kernels)])
        x = self.drop_path(x, training=training)
        return ops.reshape(x, (-1, n_steps, n_channels))

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], self.stop_index - self.start_index)

    def get_config(self):
        return {**super().get_config(),
                'start_index': self.start_index,
                'stop_index': self.stop_index,
                'kernel_size': self.kernel_size,
                'num_heads': self.num_heads,
                'drop_path_rate': self.drop_path_rate}


def mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = layers.Dense(units, activation='swish')(x)
        x = layers.Dropout(dropout_rate)(x)
    return x


def transformer_mlp(x, dropout_rate):
    n_channels = x.shape[-1]
    x = layers.Dense(n_channels * 2, activation='swish')(x)
    x = layers.Dropout(dropout_rate)(x)
    return layers.Dense(n_channels)(x)


def conv_block(x, filters=16, kernel_size=3, strides=2):
    return layers.Conv1D(filters, kernel_size, strides=strides, activation='swish', padding='same')(x)


def inverted_residual_block(x, expanded_channels, output_channels, strides=1):
    m = layers.Conv1D(expanded_channels, 1, padding='same', use_bias=False)(x)
    m = layers.BatchNormalization()(m)
    m = layers.Activation('swish')(m)

    if strides == 2:
        m = layers.ZeroPadding1D(padding=1)(m)
    m = layers.DepthwiseConv1D(3, strides=strides, padding='same' if strides == 1 else 'valid', use_bias=False)(m)
    m = layers.BatchNormalization()(m)
    m = layers.Activation('swish')(m)

    m = layers.Conv1D(output_channels, 1, padding='same', use_bias=False)(m)
    m = layers.BatchNormalization()(m)

    if x.shape[-1] == output_channels and strides == 1:
        return layers.Add()([m, x])
    return m


def mv2_block(x, expansion_factor, filter_count):
    for n_in, n_out, strides in ((0, 1, 1), (1, 2, 2), (2, 2, 1), (2, 2, 1), (2, 3, 2)):
        x = inverted_residual_block(x, filter_count[n_in] * expansion_factor, filter_count[n_out], strides=strides)
    return x


def transformer_block(x, num_blocks, projection_dim, dropout_rate=0.3, num_heads=2):
    for _ in range(num_blocks):
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        x1 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=projection_dim, dropout=dropout_rate)(x1, x1)
        x2 = layers.Add()([x1, x])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x = layers.Add()([transformer_mlp(x3, dropout_rate), x2])
    return x


def mobilevit_block(x, num_blocks, projection_dim):
    y = conv_block(x, projection_dim, strides=1)
    y = conv_block(y, projection_dim, kernel_size=1, strides=1)
    y = transformer_block(y, num_blocks, projection_dim)
    y = conv_block(y, x.shape[-1], kernel_size=1, strides=1)
    y = layers.Concatenate()([x, y])
    return conv_block(y, projection_dim, strides=1)


def sensor_wise_transformer_block(x, num_blocks, projection_dim, kernel_size=4, dropout_rate=0.3, num_heads=2):
    quarter = projection_dim // 4
    half = projection_dim // 2

    for drop_path_rate in np.linspace(0, dropout_rate, num_blocks).tolist():
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        local = LiteFormer(quarter, quarter + half, kernel_size, num_heads, drop_path_rate)(x1)
        acc = SensorWiseMHA(quarter, num_heads, 0, quarter, dropout_rate, drop_path_rate)(x1)
        gyro = SensorWiseMHA(quarter, num_heads, quarter + half, projection_dim, dropout_rate, drop_path_rate)(x1)
        x2 = layers.Add()([layers.Concatenate()([acc, local, gyro]), x])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = DropPath(drop_path_rate)(transformer_mlp(x3, dropout_rate))
        x = layers.Add()([x3, x2])
    return x


def sensor_wise_hart(acc, gyro, num_blocks, projection_dim):
    half = projection_dim // 2

    def project(x):
        return conv_block(conv_block(x, half, strides=1), half, kernel_size=1, strides=1)

    def fuse(x, features):
        y = conv_block(features, x.shape[-1], kernel_size=1, strides=1)
        return conv_block(layers.Concatenate()([x, y]), half, strides=1)

    x = layers.Concatenate()([project(acc), project(gyro)])
    x = sensor_wise_transformer_block(x, num_blocks, projection_dim)
    return fuse(acc, x[:, :, :half]), fuse(gyro, x[:, :, half:])


def mobile_hart_xs(input_shape, n_classes, projection_dims, filter_count, expansion_factor, mlp_head_units, dropout_rate):
    """The first three channels are the accelerometer, and all the others go to the branch of the gyroscope."""
    inputs = Input(input_shape[1:])

    acc = mv2_block(conv_block(inputs[:, :, :3], filter_count[0]), expansion_factor, filter_count)
    gyro = mv2_block(conv_block(inputs[:, :, 3:], filter_count[0]), expansion_factor, filter_count)
    acc, gyro = sensor_wise_hart(acc, gyro, num_blocks=2, projection_dim=projection_dims[0])
    x = layers.Concatenate()([acc, gyro])
    x = layers.Dense(projection_dims[0], activation='swish')(x)
    x = layers.Dropout(dropout_rate)(x)

    x = inverted_residual_block(x, projection_dims[0] * expansion_factor, filter_count[4], strides=2)
    x = mobilevit_block(x, num_blocks=4, projection_dim=projection_dims[1])

    x = inverted_residual_block(x, projection_dims[1] * expansion_factor, filter_count[5], strides=2)
    x = mobilevit_block(x, num_blocks=3, projection_dim=projection_dims[2])
    x = conv_block(x, filter_count[6], kernel_size=1, strides=1)

    x = layers.GlobalAveragePooling1D()(x)
    x = mlp(x, mlp_head_units, dropout_rate)
    return Model(inputs, layers.Dense(n_classes, activation='softmax')(x))


def get_config(dataset, lr_magnif=1):
    return {'projection_dims': [96, 120, 144],
            'filter_count': [8, 16, 24, 32, 80, 96, 384],
            'expansion_factor': 4,
            'mlp_head_units': [1024],
            'dropout_rate': 0.3,
            'learning_rate': 0.001 * lr_magnif}


def gen_model(input_shape, n_classes, out_loss, out_activ, metrics, config):
    config = dict(config)
    learning_rate = config.pop('learning_rate')
    m = mobile_hart_xs(input_shape, n_classes, **config)
    m.compile(loss=out_loss,
              optimizer=Adam(learning_rate=learning_rate, amsgrad=True),
              weighted_metrics=metrics)
    return m


def gen_preconfiged_model(input_shape, n_classes, out_loss, out_activ, dataset, metrics=['accuracy'], lr_magnif=1):
    config = get_config(dataset, lr_magnif)
    return gen_model(input_shape, n_classes, out_loss, out_activ, metrics, config), config


def get_optim_config(dataset, trial, lr_magnif=1):
    raise NotImplementedError("No config for optimization")


def get_dnn_framework_name():
    return 'tensorflow'
