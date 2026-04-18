import tensorflow as tf
model = tf.keras.models.load_model('../best_model.keras')
for layer in model.layers:
    print(layer.name, layer.__class__.__name__)
