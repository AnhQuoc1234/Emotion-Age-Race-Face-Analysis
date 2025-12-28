from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np

TARGET_SIZE = (128, 128) 

def create_data_generators(X_train, Y_train_labels, X_val, Y_val_labels, batch_size=64):

    # Training Data Augmentation & Preprocessing
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input, 
        
        rotation_range=15,        # Randomly rotate images (0-15 degrees)
        width_shift_range=0.15,   # Randomly shift images horizontally
        height_shift_range=0.15,  # Randomly shift images vertically
        shear_range=0.15,         # Shear transformations
        zoom_range=0.15,          # Random zoom
        horizontal_flip=True,     # Randomly flip images horizontally
        fill_mode='nearest'       # Strategy for filling in newly created pixels
    )
    
    # Validation Data Preprocessing
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    
    return train_datagen, val_datagen


