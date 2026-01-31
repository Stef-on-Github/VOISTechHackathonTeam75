import os

# STEP 1: STRICT GPU DISABLE (Must be first)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import numpy as np

# STEP 2: DEFINE CUSTOM LAYER
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(TemporalAttention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(1,), initializer='zeros', trainable=True)
    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        e = tf.squeeze(e, axis=-1)
        a = tf.nn.softmax(e, axis=1)
        context = tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)
        return context

# STEP 3: RECONSTRUCT WITH MOBILE-FRIENDLY LSTM
def build_mobile_model(input_shape, num_classes):
    inputs = tf.keras.layers.Input(shape=input_shape)
    lstm_cell = tf.keras.layers.LSTMCell(128)
    lstm_out = tf.keras.layers.RNN(lstm_cell, return_sequences=True)(inputs)
    attention_out = TemporalAttention()(lstm_out)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(attention_out)
    return tf.keras.models.Model(inputs=inputs, outputs=outputs)

# Constants from architecture configuration [cite: 908-914]
SEQUENCE_LENGTH = 30
FEATURES_PER_FRAME = 1680
NUM_CLASSES = 21 

mobile_model = build_mobile_model((SEQUENCE_LENGTH, FEATURES_PER_FRAME), NUM_CLASSES)

# STEP 4: TRANSFER WEIGHTS FROM GPU MODEL (FIXED PATH)
# Using 'r' prefix for raw string to handle Windows backslashes correctly
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Check your path! File not found at: {MODEL_PATH}")

    original_model = tf.keras.models.load_model(
        MODEL_PATH, 
        custom_objects={'TemporalAttention': TemporalAttention}
    )
    
    mobile_model.set_weights(original_model.get_weights())
    print("✅ Weights successfully migrated to CPU-safe architecture.")
except Exception as e:
    print(f"❌ Error during migration: {e}")
    exit()

# STEP 5: CONVERT TO TFLITE
converter = tf.lite.TFLiteConverter.from_keras_model(mobile_model)
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS, 
    tf.lite.OpsSet.SELECT_TF_OPS    
]
converter._experimental_lower_tensor_list_ops = True
converter.optimizations = [tf.lite.Optimize.DEFAULT]

try:
    tflite_model = converter.convert()
    with open('asl_model_final.tflite', 'wb') as f:
        f.write(tflite_model)
    print("🚀 SUCCESS: 'asl_model_final.tflite' is ready for Android!")
except Exception as e:
    print(f"❌ Conversion failed: {e}")