import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
import os
import sys

# ==========================================
# CONFIGURATION
# ==========================================
BATCH_SIZE = 128
EPOCHS = 300
LEARNING_RATE = 0.1
MOMENTUM = 0.9
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.2


print("Loading CIFAR-10...")
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

#  float32 constants
mean = np.array([0.4914, 0.4822, 0.4465], dtype='float32')
std = np.array([0.2023, 0.1994, 0.2010], dtype='float32')

x_train = (x_train.astype('float32') / 255.0 - mean) / std
x_test = (x_test.astype('float32') / 255.0 - mean) / std

y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

def sample_beta_distribution(size, concentration_0=0.2, concentration_1=0.2):
    gamma_1_sample = tf.random.gamma(shape=[size], alpha=concentration_1, dtype=tf.float32)
    gamma_2_sample = tf.random.gamma(shape=[size], alpha=concentration_0, dtype=tf.float32)
    return gamma_1_sample / (gamma_1_sample + gamma_2_sample)

def mix_up(ds_one, ds_two, alpha=0.2):
    images_one, labels_one = ds_one
    images_two, labels_two = ds_two
    batch_size = tf.shape(images_one)[0]

    l = sample_beta_distribution(batch_size, alpha, alpha)
    x_l = tf.reshape(l, (batch_size, 1, 1, 1))
    y_l = tf.reshape(l, (batch_size, 1))

    # Type safety check
    images_one = tf.cast(images_one, tf.float32)
    images_two = tf.cast(images_two, tf.float32)
    labels_one = tf.cast(labels_one, tf.float32)
    labels_two = tf.cast(labels_two, tf.float32)

    images = images_one * x_l + images_two * (1 - x_l)
    labels = labels_one * y_l + labels_two * (1 - y_l)
    return (images, labels)

def get_dataset(x, y, batch_size, is_training=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    
    if is_training:
        ds = ds.shuffle(10000)
        
        def augment(image, label):
            image = tf.image.resize_with_crop_or_pad(image, 40, 40)
            image = tf.image.random_crop(image, [32, 32, 3])
            image = tf.image.random_flip_left_right(image)
            return image, label
            
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Mixup requires zipping the dataset with itself
        ds_mu = ds.batch(batch_size, drop_remainder=True)
        ds = ds.batch(batch_size, drop_remainder=True)
        ds = tf.data.Dataset.zip((ds, ds_mu))
        ds = ds.map(lambda ds1, ds2: mix_up(ds1, ds2, alpha=MIXUP_ALPHA), 
                   num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)
        
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = get_dataset(x_train, y_train, BATCH_SIZE, is_training=True)
test_ds = get_dataset(x_test, y_test, BATCH_SIZE, is_training=False)


@tf.keras.utils.register_keras_serializable(package="Custom")
class WarmUpCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_learning_rate, decay_steps, warmup_steps=0, alpha=0.0):
        super(WarmUpCosineDecay, self).__init__()
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.alpha = alpha

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        
        def warmup():
            return self.initial_learning_rate * (step / self.warmup_steps)

        def cosine_decay():
            completed_fraction = (step - self.warmup_steps) / (self.decay_steps - self.warmup_steps)
            cosine_decayed = 0.5 * (1.0 + tf.cos(np.pi * completed_fraction))
            decayed = (1 - self.alpha) * cosine_decayed + self.alpha
            return self.initial_learning_rate * decayed

        return tf.cond(step < self.warmup_steps, warmup, cosine_decay)

    def get_config(self):
        return {
            "initial_learning_rate": self.initial_learning_rate,
            "decay_steps": self.decay_steps,
            "warmup_steps": self.warmup_steps,
            "alpha": self.alpha
        }

total_steps = int((len(x_train) / BATCH_SIZE) * EPOCHS)
lr_schedule = WarmUpCosineDecay(
    initial_learning_rate=LEARNING_RATE,
    decay_steps=total_steps,
    warmup_steps=int(0.05 * total_steps), # 5% warmup
    alpha=0.001
)

# ==========================================
# 3. TRAINING
# ==========================================
def train_sota(model_path):
    print(f"\nLOADING MODEL: {model_path}")
    try:
        model = keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(model.summary())
    # Optimizer SOTA for CIFAR: SGD + Momentum + Nesterov
    optimizer = keras.optimizers.SGD(
        learning_rate=lr_schedule, 
        momentum=MOMENTUM, 
        nesterov=True
    )

    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)

    model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])
    
    print("Starting SOTA Training...")
    
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            "sota_best_model.keras", monitor='val_accuracy', save_best_only=True, verbose=1
        ),
        keras.callbacks.TensorBoard(log_dir='./logs_sota')
    ]

    try:
        model.fit(
            train_ds,
            epochs=EPOCHS,
            validation_data=test_ds,
            callbacks=callbacks,
            verbose=1
        )
    except KeyboardInterrupt:
        print("Interrupted.")

    # Final Eval
    best = keras.models.load_model("best_model.keras")
    _, acc = best.evaluate(test_ds)
    print(f"FINAL ACCURACY: {acc*100:.2f}%")

if __name__ == "__main__":
    #  this filename must be the actual models file
    MODEL_FILE = "best_AblationStudy_reanneal_frequency_100_seed43_seed43_modelNo2835_cost_7.1493.keras"
    if os.path.exists(MODEL_FILE):
        train_sota(MODEL_FILE)
