import tensorflow as tf
import pickle
import os

# Update these paths to match your PC's folders
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'
ACTIONS_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions_v2.pkl'

# Define your Custom Layer exactly as before
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs): super(TemporalAttention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(1,), initializer='zeros', trainable=True)
    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.squeeze(e, axis=-1), axis=1)
        return tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)

print("Loading Keras model...")
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'TemporalAttention': TemporalAttention})

# --- CRITICAL FIXES FOR ANDROID COMPATIBILITY ---
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 1. Enable standard TFLite ops ONLY (This ensures no Flex ops sneak in)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

# 2. ALLOW Tensor List lowering (Crucial for LSTM compatibility)
# You previously had this set to False, which forced the Flex Op usage.
converter._experimental_lower_tensor_list_ops = True

# 3. (Optional) Default optimizations can help simplify the graph
converter.optimizations = [tf.lite.Optimize.DEFAULT]

print("Converting model... (This might take a minute)")
try:
    tflite_model = converter.convert()
    
    # Save the new standard model
    with open('asl_model_v2_standard.tflite', 'wb') as f:
        f.write(tflite_model)
        
    print("SUCCESS: 'asl_model_v2_standard.tflite' created!")
    print("Use this file in your Android app. You will NOT need Flex Delegates anymore.")

except Exception as e:
    print("\nCONVERSION FAILED")
    print("This means your model uses an Op that absolutely cannot be converted to standard TFLite.")
    print("Error details:", e)