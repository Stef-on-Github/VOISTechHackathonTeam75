import tensorflow as tf
import pickle

# Update paths as needed
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'

# Define Custom Layer (Must match training exactly)
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs): super(TemporalAttention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(1,), initializer='zeros', trainable=True)
    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.squeeze(e, axis=-1), axis=1)
        return tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'TemporalAttention': TemporalAttention})

# --- THE FIX: CONCRETE FUNCTION WITH FIXED SHAPE ---
# We force the model to accept ONLY batch_size=1 and steps=30
run_model = tf.function(lambda x: model(x))
concrete_func = run_model.get_concrete_function(
    tf.TensorSpec([1, 30, 1680], model.inputs[0].dtype)
)

print("Converting with fixed input shape [1, 30, 1680]...")

converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])

# 1. Force Standard Ops
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

# 2. Lower Tensor Lists (The "Unrolling" Magic)
converter._experimental_lower_tensor_list_ops = True

# 3. Optional: Add default optimization
converter.optimizations = [tf.lite.Optimize.DEFAULT]

try:
    tflite_model = converter.convert()
    
    with open('asl_model_v2_static.tflite', 'wb') as f:
        f.write(tflite_model)
        
    print("\nSUCCESS: 'asl_model_v2_static.tflite' created!")
    print("This model uses ONLY standard ops and should work on Android without Flex Delegate.")

except Exception as e:
    print("\nCONVERSION FAILED AGAIN")
    print("Error:", e)