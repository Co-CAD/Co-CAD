import tensorflow as tf
from tensorflow.keras import backend as K

def weighted_mse_loss(y_true, y_pred):
    mse = K.square(y_pred - y_true)
    weights = K.exp(y_true * 0.1)
    return K.mean(mse * weights)

def correlation_enhanced_loss(y_true, y_pred):
    mse = K.mean(K.square(y_pred - y_true))
    y_pred_mean, y_true_mean = K.mean(y_pred), K.mean(y_true)
    y_pred_centered, y_true_centered = y_pred - y_pred_mean, y_true - y_true_mean
    covariance = K.mean(y_pred_centered * y_true_centered)
    y_pred_std = K.sqrt(K.mean(K.square(y_pred_centered)))
    y_true_std = K.sqrt(K.mean(K.square(y_true_centered)))
    correlation = covariance / (y_pred_std * y_true_std + K.epsilon())
    return mse - 0.3 * correlation

def ranking_loss(y_true, y_pred):
    mse = K.mean(K.square(y_pred - y_true))
    batch_size = K.cast(K.shape(y_pred)[0], 'int32')
    indices = tf.range(0, batch_size)
    i, j = tf.meshgrid(indices, indices)
    mask = tf.cast(tf.not_equal(i, j), tf.float32)
    y_true_i, y_true_j = tf.gather(y_true, i), tf.gather(y_true, j)
    y_pred_i, y_pred_j = tf.gather(y_pred, i), tf.gather(y_pred, j)
    ranking_inconsistency = tf.abs(tf.sign(y_true_i - y_true_j) - tf.sign(y_pred_i - y_pred_j)) * mask
    ranking_loss_val = tf.reduce_mean(ranking_inconsistency) * 0.5
    return 0.8 * mse + 0.2 * ranking_loss_val

def adaptive_compound_loss(y_true, y_pred):
    mse = K.mean(K.square(y_pred - y_true))
    rel_errors = K.abs(y_true - y_pred) / (K.abs(y_true) + K.epsilon())
    activity_weights = K.sigmoid((y_true - K.mean(y_true)) * 0.5)
    return 0.6 * mse + 0.4 * K.mean(rel_errors * activity_weights)

def get_loss_function(loss_type=0):
    loss_functions = {
        0: 'mse',
        1: weighted_mse_loss,
        2: correlation_enhanced_loss,
        3: ranking_loss,
        4: adaptive_compound_loss
    }
    return loss_functions.get(loss_type, 'mse')

def get_custom_objects():
    from ..models.attention_modules import SimAM, CoordinateAttention, ECABlock, SEBlock, SpatialAttention, CBAM, GEBlock
    
    return {
        'weighted_mse_loss': weighted_mse_loss,
        'correlation_enhanced_loss': correlation_enhanced_loss,
        'ranking_loss': ranking_loss,
        'adaptive_compound_loss': adaptive_compound_loss,

        'SimAM': SimAM,
        'CoordinateAttention': CoordinateAttention,
        'ECABlock': ECABlock,
        'SEBlock': SEBlock,
        'SpatialAttention': SpatialAttention,
        'CBAM': CBAM,
        'GEBlock': GEBlock
    }
