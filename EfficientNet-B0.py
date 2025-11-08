import tensorflow as tf
import numpy as np

# Optimize TensorFlow for Ryzen 5 5600U (CPU)
tf.config.threading.set_intra_op_parallelism_threads(12)
tf.config.threading.set_inter_op_parallelism_threads(6)
tf.config.optimizer.set_jit(True)  # Enable XLA for faster computation

def attention_block(x, g, inter_channel):
    """
    Attention block for better feature refinement.
    """
    theta_x = tf.keras.layers.Conv2D(inter_channel, (1, 1), strides=(1, 1))(x)
    phi_g = tf.keras.layers.Conv2D(inter_channel, (1, 1), strides=(1, 1))(g)
    f = tf.keras.layers.Activation('relu')(tf.keras.layers.add([theta_x, phi_g]))
    psi_f = tf.keras.layers.Conv2D(1, (1, 1), strides=(1, 1))(f)
    rate = tf.keras.layers.Activation('sigmoid')(psi_f)
    return tf.keras.layers.multiply([x, rate])

def efficientnet_b0_model(width, height, lr, output=9, model_name='efficientnet_b0'):
    """
    Enhanced EfficientNet-B0 for real-time GTA 5 autonomous driving.
    """
    # Input layer with normalization
    inputs = tf.keras.layers.Input(shape=(width, height, 3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    
    # Base model with pretrained weights
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(width, height, 3), 
        include_top=False, 
        weights='imagenet'
    )
    
    # Freeze fewer layers for better adaptation to driving
    for layer in base_model.layers[:-40]:  # Reduced frozen layers
        layer.trainable = False
    
    x = base_model(x)
    
    # Add attention mechanism
    attention_output = attention_block(x, x, 256)
    x = tf.keras.layers.Add()([x, attention_output])
    
    # Enhanced feature extraction with spatial attention
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    # Reduced network depth for faster inference
    x = tf.keras.layers.Dense(512, activation='relu', 
                            kernel_regularizer=tf.keras.regularizers.l2(0.005),  # Reduced regularization
                            kernel_initializer='he_normal')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)  # Reduced dropout
    
    x = tf.keras.layers.Dense(256, activation='relu',
                            kernel_regularizer=tf.keras.regularizers.l2(0.005),
                            kernel_initializer='he_normal')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.1)(x)  # Reduced dropout
    
    # Output layer with reduced label smoothing
    outputs = tf.keras.layers.Dense(output, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)
    
    # Faster learning rate schedule
    initial_learning_rate = lr
    decay_steps = 500  # Reduced decay steps
    decay_rate = 0.95  # Slower decay
    
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=initial_learning_rate,
        decay_steps=decay_steps,
        decay_rate=decay_rate,
        staircase=True
    )
    
    # Compile with enhanced optimizer settings
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=lr_schedule,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            amsgrad=True
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),  # Reduced label smoothing
        metrics=['accuracy', 
                tf.keras.metrics.AUC(),
                tf.keras.metrics.Precision(),
                tf.keras.metrics.Recall()]
    )
    
    return model

def get_callbacks(model_name, log_dir):
    """
    Get enhanced callbacks for training.
    """
    return [
        tf.keras.callbacks.ModelCheckpoint(
            model_name,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.7,  # Slower learning rate reduction
            patience=3,   # Reduced patience
            min_lr=1e-5,  # Higher minimum learning rate
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=7,   # Reduced patience
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )
    ]

def predict_with_confidence(model, frame, confidence_threshold=0.7):
    """
    Make predictions with confidence thresholding for more decisive actions.
    """
    prediction = model.predict(frame, verbose=0)
    max_prob = np.max(prediction)
    
    if max_prob >= confidence_threshold:
        return np.argmax(prediction)
    else:
        # If confidence is low, maintain current action or choose a safe default
        return np.argmax(prediction)  # You might want to implement a different fallback strategy

if __name__ == '__main__':
    model = efficientnet_b0_model(224, 224, 1e-4)
    model.summary()
    print("Enhanced EfficientNet-B0 Model Created Successfully!")
