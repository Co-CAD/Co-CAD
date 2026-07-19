from tensorflow.keras import layers, models, optimizers
from .attention_modules import get_attention_layer
from ..utils.losses import get_loss_function

def build_cnn12ae_model(input_shape, attention_type='simam', 
                         attention_positions=[True, False, True],
                         loss_type=0, learning_rate=0.00001):
    inputs = layers.Input(shape=input_shape, name='input')
    x = inputs
    
    # Block 1
    x = layers.Conv2D(233, kernel_size=(1, input_shape[1]), activation='relu', padding='valid', name='conv1')(x)
    if attention_positions[0]:
        attn = get_attention_layer(attention_type)
        if attn: x = attn(x)
    x = layers.AveragePooling2D(pool_size=(2,1), strides=(2,1), padding='valid', name='pool1')(x)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Reshape((x.shape[1], x.shape[3]))(x)
    x = layers.LocallyConnected1D(128, kernel_size=3, activation='relu', padding='valid', name='lc1')(x)
    
    # Block 2
    x = layers.Reshape((x.shape[1], x.shape[2], 1))(x)
    x = layers.Conv2D(233, kernel_size=(1, 128), activation='relu', padding='valid', name='conv2')(x)
    if attention_positions[1]:
        attn = get_attention_layer(attention_type)
        if attn: x = attn(x)
    x = layers.AveragePooling2D(pool_size=(2,1), strides=(2,1), padding='valid', name='pool2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Reshape((x.shape[1], x.shape[3]))(x)
    x = layers.LocallyConnected1D(64, kernel_size=3, activation='relu', padding='valid', name='lc2')(x)

    # Block 3
    x = layers.Reshape((x.shape[1], x.shape[2], 1))(x)
    x = layers.Conv2D(233, kernel_size=(1, 64), activation='relu', padding='valid', name='conv3')(x)
    if attention_positions[2]:
        attn = get_attention_layer(attention_type)
        if attn: x = attn(x)
    x = layers.AveragePooling2D(pool_size=(2,1), strides=(2,1), padding='valid', name='pool3')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.Reshape((x.shape[1], x.shape[3]))(x)
    x = layers.LocallyConnected1D(338, kernel_size=3, activation='relu', padding='valid', name='lc3')(x)
    
    x = layers.Flatten()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(120, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(87, activation='relu')(x)
    outputs = layers.Dense(1, name='output')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate), 
                  loss=get_loss_function(loss_type), metrics=['mae'])
    return model
