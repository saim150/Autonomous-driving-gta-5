import os
import sys
import numpy as np
import tensorflow as tf
import logging
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight
import albumentations as A
from sklearn.model_selection import train_test_split
from datetime import datetime

# Environment variable for TensorFlow optimization
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"  # Enable OneDNN optimizations for CPU
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Reduce TensorFlow logging
os.environ["TF_NUM_INTEROP_THREADS"] = "6"  # Set to number of physical cores
os.environ["TF_NUM_INTRAOP_THREADS"] = "12"  # Set to number of logical cores

# Paths and Constants
WIDTH, HEIGHT = 224, 224
BATCH_SIZE = 16  # Smaller batch size for better generalization
EPOCHS = 150  # More epochs since we have early stopping
DATA_DIR = "F:/FYP2/data"
MODEL_NAME = "F:/FYP2/models/sentnet_color_2d.keras"
LR = 5e-4  # Slightly lower learning rate for more stable training
LOG_DIR = "F:/FYP2/logs"
NUM_CLASSES = 4

# Ensure directories exist
for directory in [LOG_DIR, os.path.dirname(MODEL_NAME)]:
    os.makedirs(directory, exist_ok=True)

# Logging setup
log_file = os.path.join(LOG_DIR, "train_log.txt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file)]
)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.addHandler(console_handler)

# Log system information
logger.info(f"TensorFlow version: {tf.__version__}")
logger.info(f"Number of CPU cores: {os.environ['TF_NUM_INTEROP_THREADS']}")
logger.info(f"Number of CPU threads: {os.environ['TF_NUM_INTRAOP_THREADS']}")
logger.info(f"Batch size: {BATCH_SIZE}")
logger.info(f"Learning rate: {LR}")

# Enhanced Data Augmentation Configuration
augmentation = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
    A.RandomGamma(gamma_limit=(80, 120), p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.RandomRotate90(p=0.3),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
    A.CoarseDropout(max_holes=8, max_height=32, max_width=32, min_holes=5, p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], p=1.0),
])

def load_and_balance_data(data_dir):
    """Load and balance the training data."""
    logger.info("Loading and balancing data...")
    
    # Load all .npz files
    all_screens = []
    all_outputs = []
    
    for file in os.listdir(data_dir):
        if file.endswith('.npz'):
            data = np.load(os.path.join(data_dir, file))
            screens = data['screens']
            outputs = data['outputs'][:, :4]  # Only take first 4 columns
            
            # Get action distribution
            action_counts = np.sum(outputs, axis=0)
            logger.info(f"File {file} action distribution: {action_counts}")
            
            all_screens.append(screens)
            all_outputs.append(outputs)
    
    X = np.concatenate(all_screens, axis=0)
    y = np.concatenate(all_outputs, axis=0)
    
    # Get total distribution
    total_distribution = np.sum(y, axis=0)
    logger.info(f"Total distribution before balancing: {total_distribution}")
    
    # Calculate class weights
    total_samples = np.sum(total_distribution)
    class_weights = {i: total_samples / (NUM_CLASSES * count) for i, count in enumerate(total_distribution)}
    logger.info(f"Class weights: {class_weights}")
    
    # Split without balancing
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    logger.info(f"Training set shape: {X_train.shape}")
    logger.info(f"Validation set shape: {X_val.shape}")
    
    return X_train, X_val, y_train, y_val, class_weights

def apply_augmentation(image):
    """Apply data augmentation to a single image."""
    augmented = augmentation(image=image)
    return augmented['image']

def create_data_generator(X, y, batch_size, class_weights=None, augment=True):
    """Create a data generator with augmentation and class weight support."""
    while True:
        indices = np.random.permutation(len(X))
        for i in range(0, len(X), batch_size):
            batch_indices = indices[i:i + batch_size]
            batch_X = X[batch_indices]
            batch_y = y[batch_indices]
            
            if augment:
                batch_X = np.array([apply_augmentation(img) for img in batch_X])
            
            # Apply class weights if provided
            if class_weights is not None:
                sample_weights = np.ones(len(batch_y))
                for class_idx, weight in class_weights.items():
                    sample_weights[batch_y[:, class_idx] == 1] = weight
                yield batch_X, batch_y, sample_weights
            else:
                yield batch_X, batch_y

def focal_loss(gamma=2., alpha=.25):
    def focal_loss_fixed(y_true, y_pred):
        # Clip predictions to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1. - tf.keras.backend.epsilon())
        
        # Calculate focal loss
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow(1. - y_pred, gamma)
        focal_loss = weight * cross_entropy
        
        return tf.reduce_mean(focal_loss)
    return focal_loss_fixed

def create_model():
    """Create an improved model architecture with better feature extraction."""
    # Input layer
    inputs = tf.keras.layers.Input(shape=(WIDTH, HEIGHT, 3))
    
    # Initial convolution block with larger filters
    x = tf.keras.layers.Conv2D(64, (7, 7), strides=2, padding='same',
                             kernel_regularizer=tf.keras.regularizers.l2(0.0001))(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling2D((3, 3), strides=2)(x)
    
    # Enhanced residual blocks with squeeze-and-excitation
    def se_block(x, ratio=16):
        channels = x.shape[-1]
        se = tf.keras.layers.GlobalAveragePooling2D()(x)
        se = tf.keras.layers.Dense(channels // ratio, activation='relu')(se)
        se = tf.keras.layers.Dense(channels, activation='sigmoid')(se)
        se = tf.keras.layers.Reshape((1, 1, channels))(se)
        return tf.keras.layers.Multiply()([x, se])
    
    def residual_block(x, filters, kernel_size=3, stride=1):
        shortcut = x
        
        if shortcut.shape[-1] != filters or stride != 1:
            shortcut = tf.keras.layers.Conv2D(filters, (1, 1), strides=stride, padding='same',
                                            kernel_regularizer=tf.keras.regularizers.l2(0.0001))(shortcut)
            shortcut = tf.keras.layers.BatchNormalization()(shortcut)
        
        x = tf.keras.layers.Conv2D(filters, kernel_size, strides=stride, padding='same',
                                 kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        
        x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same',
                                 kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        
        x = tf.keras.layers.Add()([shortcut, x])
        x = tf.keras.layers.Activation('relu')(x)
        x = se_block(x)  # Add squeeze-and-excitation
        return x
    
    # Main network with more layers and increased capacity
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 128)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = residual_block(x, 256, stride=2)
    x = residual_block(x, 256)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = residual_block(x, 512, stride=2)
    x = residual_block(x, 512)
    
    # Global context
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # Dense layers with increased capacity and regularization
    x = tf.keras.layers.Dense(2048, kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    x = tf.keras.layers.Dense(1024, kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    
    # Compile model with improved optimizer settings
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LR,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07
    )
    
    model.compile(
        optimizer=optimizer,
        loss=focal_loss(gamma=2., alpha=.25),
        metrics=['accuracy', 
                tf.keras.metrics.Precision(),
                tf.keras.metrics.Recall(),
                tf.keras.metrics.AUC()]
    )
    
    return model

def train_model():
    """Train the model with enhanced monitoring and callbacks."""
    # Load data
    X_train, X_val, y_train, y_val, class_weights = load_and_balance_data(DATA_DIR)
    
    # Create data generators with enhanced augmentation and class weights
    train_generator = create_data_generator(X_train, y_train, BATCH_SIZE, class_weights=class_weights, augment=True)
    val_generator = create_data_generator(X_val, y_val, BATCH_SIZE, augment=False)
    
    # Create model
    model = create_model()
    
    # Create callbacks with improved settings
    callbacks_list = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_NAME,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.1,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=f'logs/{datetime.now().strftime("%Y%m%d-%H%M%S")}',
            histogram_freq=1
        )
    ]
    
    # Train model with class weights
    logger.info("Starting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=val_generator,
        validation_steps=len(X_val) // BATCH_SIZE,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Save final model
    model.save(MODEL_NAME)
    logger.info("Training complete!")

if __name__ == "__main__":
    train_model()
