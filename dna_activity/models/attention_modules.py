import tensorflow as tf
from tensorflow.keras import layers

# ==================== 1. SimAM  ====================
class SimAM(layers.Layer):
    """Simple Parameter-Free Attention Module
    PAPER: SimAM: A Simple, Parameter-Free Attention Module for Convolutional Neural Networks (2021)
    """
    def __init__(self, e_lambda=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.e_lambda = e_lambda
    
    def call(self, inputs):
        h = tf.shape(inputs)[1]
        w = tf.shape(inputs)[2]
        mu = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        x_mu_square = tf.square(inputs - mu)
        n = tf.cast(h * w - 1, dtype=inputs.dtype)
        variance = tf.reduce_sum(x_mu_square, axis=[1, 2], keepdims=True) / n
        denominator = 4 * (variance + self.e_lambda) + 1e-6
        y = x_mu_square / denominator + 0.5
        return inputs * tf.nn.sigmoid(y)
    
    def get_config(self):
        config = super().get_config()
        config.update({"e_lambda": self.e_lambda})
        return config

# ==================== 2. ECA-Net ====================
class ECABlock(layers.Layer):
    """Efficient Channel Attention
    PAPER: ECA-Net: Efficient Channel Attention for Deep CNNs (CVPR 2020)
    """
    def __init__(self, k_size=5, **kwargs):
        super().__init__(**kwargs)
        self.k_size = k_size
    
    def build(self, input_shape):
        self.gap = layers.GlobalAveragePooling2D(name='eca_gap')
        self.conv = layers.Conv1D(1, kernel_size=self.k_size, padding='same', use_bias=False)
    
    def call(self, inputs):
        y = self.gap(inputs)
        y = tf.expand_dims(y, axis=-1)
        y = self.conv(y)
        y = tf.nn.sigmoid(y)
        y = tf.squeeze(y, axis=-1)
        y = tf.reshape(y, (-1, 1, 1, tf.shape(inputs)[-1]))
        return inputs * y
    
    def get_config(self):
        config = super().get_config()
        config.update({"k_size": self.k_size})
        return config

# ==================== 3. SE-Block ====================
class SEBlock(layers.Layer):
    """Squeeze-and-Excitation Block
    PAPER: Squeeze-and-Excitation Networks (CVPR 2018)
    """
    def __init__(self, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
    
    def build(self, input_shape):
        channels = input_shape[-1]
        self.gap = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(channels // self.reduction, activation='relu', use_bias=False)
        self.fc2 = layers.Dense(channels, activation='sigmoid', use_bias=False)
    
    def call(self, inputs):
        y = self.gap(inputs)
        y = self.fc1(y)
        y = self.fc2(y)
        y = tf.reshape(y, (-1, 1, 1, tf.shape(inputs)[-1]))
        return inputs * y
    
    def get_config(self):
        config = super().get_config()
        config.update({"reduction": self.reduction})
        return config

# ==================== 4. Spatial Attention ====================
class SpatialAttention(layers.Layer):
    """Spatial Attention Module
    PAPER: CBAM (ECCV 2018) - Spatial Attention part
    """
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
    
    def build(self, input_shape):
        self.conv = layers.Conv2D(1, kernel_size=self.kernel_size, padding='same', activation='sigmoid', use_bias=False)
    
    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        y = tf.concat([avg_pool, max_pool], axis=-1)
        y = self.conv(y)
        return inputs * y
    
    def get_config(self):
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config

# ==================== 5. CBAM ====================
class CBAM(layers.Layer):
    """Convolutional Block Attention Module
    PAPER: CBAM: Convolutional Block Attention Module (ECCV 2018)
    """
    def __init__(self, reduction=16, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        self.kernel_size = kernel_size
        self.ca = SEBlock(reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)
    
    def call(self, inputs):
        x = self.ca(inputs)
        x = self.sa(x)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction": self.reduction,
            "kernel_size": self.kernel_size
        })
        return config

# ==================== 6. Coordinate Attention ====================
class CoordinateAttention(layers.Layer):
    """Coordinate Attention for Efficient Mobile Network Design (CVPR 2021)"""
    def __init__(self, reduction=32, **kwargs):
        super(CoordinateAttention, self).__init__(**kwargs)
        self.reduction = reduction
    
    def build(self, input_shape):
        channels = input_shape[-1]
        self.conv1 = layers.Conv2D(channels // self.reduction, kernel_size=1, activation='relu', padding='same')
        self.conv_h = layers.Conv2D(channels, kernel_size=1)
        self.conv_w = layers.Conv2D(channels, kernel_size=1)
    
    def call(self, inputs):
        shape = tf.shape(inputs)
        b, h, w, c = shape[0], shape[1], shape[2], shape[3]
        x_h = tf.reduce_mean(inputs, axis=2, keepdims=True)
        x_w = tf.reduce_mean(inputs, axis=1, keepdims=True)
        x_w = tf.transpose(x_w, [0, 2, 1, 3])
        y = tf.concat([x_h, x_w], axis=1)
        y = self.conv1(y)
        x_h_prime, x_w_prime = tf.split(y, [h, w], axis=1)
        x_w_prime = tf.transpose(x_w_prime, [0, 2, 1, 3])
        a_h = tf.nn.sigmoid(self.conv_h(x_h_prime))
        a_w = tf.nn.sigmoid(self.conv_w(x_w_prime))
        return inputs * a_h * a_w
    
    def get_config(self):
        config = super(CoordinateAttention, self).get_config()
        config.update({"reduction": self.reduction})
        return config

# ==================== 7. Gather-Excite (GE) Block ====================
class GEBlock(layers.Layer):
    """Gather-Excite: Exploiting Context in Convolutional Neural Networks (NeurIPS 2018)"""
    def __init__(self, reduction=8, gather='avg', **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        self.gather = gather
    
    def build(self, input_shape):
        channels = input_shape[-1]
        self.conv_expand = layers.Conv2D(channels, kernel_size=1, activation='sigmoid', padding='same')
    
    def call(self, inputs):
        if self.gather == 'avg':
            y = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        else:
            y = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        y = tf.image.resize(y, [tf.shape(inputs)[1], tf.shape(inputs)[2]])
        y = self.conv_expand(y)
        return inputs * y
    
    def get_config(self):
        config = super().get_config()
        config.update({"reduction": self.reduction, "gather": self.gather})
        return config

def get_attention_layer(attention_type, **kwargs):
    attention_dict = {
        'none': None,
        'simam': SimAM,
        'eca': ECABlock,
        'se': SEBlock,
        'spatial': SpatialAttention,
        'cbam': CBAM,
        'ca': CoordinateAttention,
        'ge': GEBlock
    }
    if attention_type not in attention_dict:
        raise ValueError(f"Unknown attention type: {attention_type}")
    attention_class = attention_dict[attention_type]
    return attention_class(**kwargs) if attention_class else None
