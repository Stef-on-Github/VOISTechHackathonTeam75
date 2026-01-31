import tensorflow as tf
import pickle
import os

# Load your model (update paths if needed)
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'
ACTIONS_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions_v2.pkl'

class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs): super(TemporalAttention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(1,), initializer='zeros', trainable=True)
    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.squeeze(e, axis=-1), axis=1)
        return tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)

model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'TemporalAttention': TemporalAttention})

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
converter._experimental_lower_tensor_list_ops = False
tflite_model = converter.convert()

# Save
with open('asl_model_v2_with_blank.tflite', 'wb') as f:
    f.write(tflite_model)

# Copy actions.pkl to same dir
with open(ACTIONS_PATH, 'rb') as f:
    actions = pickle.load(f)
with open('actions_v2.pkl', 'wb') as f:
    pickle.dump(actions, f)

print("Conversion done. Files: asl_model_v2_with_blank.tflite and actions_v2.pkl")