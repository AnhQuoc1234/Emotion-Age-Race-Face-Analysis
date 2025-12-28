import os
import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# target_size
TARGET_SIZE = (128, 128) 

def load_utkface(data_dir, target_size=TARGET_SIZE, test_size=0.2):
    #Path
    image_dir = os.path.join(data_dir, 'dataset', 'utkface', 'UTKFace')
    
    # Define race
    race_map = {0: 'White', 1: 'Black', 2: 'Asian', 3: 'Indian', 4: 'Other'}
    
    # File all files in directory 
    file_list = glob.glob(os.path.join(image_dir, '*.jpg.chip.jpg')) 
    
    images = []
    ages = [] 
    races = []
    
    print(f"Loading utk{image_dir}. Samples found {len(file_list)}")
    
    for file_path in file_list:
        file_name = os.path.basename(file_path)
        parts = file_name.split('_')
        
        if len(parts) >= 4:
            try:
                # Feature extraction from filename [age]_[gender]_[race]_[datetime].jpg
                age = int(parts[0])
                race_code = int(parts[2])
                
                # Extract unvalid data
                if age > 100 or race_code not in race_map: 
                    continue

                # Load image, convert into RGB và resize
                img = Image.open(file_path).convert('RGB')
                
                
                img = img.resize(target_size)
                
                if img.size != target_size:
                    print(f"Warning {file_path}")
                    continue
                
                img_array = np.array(img, dtype='float32') / 255.0 
                
                if img_array.shape != (*target_size, 3):
                    print(f"Warning: Image Shape Error: {file_path} has shape {img_array.shape}")
                    continue 
                
                images.append(img_array)
                ages.append(age)
                races.append(race_code)

            except ValueError:
                continue
            except Exception as e:
                continue

    print(f"DEBUG UTKFace: Samples are loading Success: {len(images)}")

    X = np.array(images, dtype='float32')
    Y_age = np.array(ages, dtype='float32') 
    Y_race = np.array(races, dtype='int32')
    
    # Y_age is 2D array for regression
    if Y_age.ndim == 1:
        Y_age = Y_age.reshape(-1, 1)
        
    # One-Hot Encoding for race labels
    Y_race_onehot = to_categorical(Y_race, num_classes=len(race_map))
    
    print(f"DEBUG UTKFace FINAL SHAPES: X:{X.shape}, Y_age:{Y_age.shape}, Y_race:{Y_race_onehot.shape}")
    
    # Splitting data into training and validation sets
    X_train, X_val, Y_age_train, Y_age_val, Y_race_train, Y_race_val = train_test_split(
        X, Y_age, Y_race_onehot, test_size=test_size, random_state=42
    )

    print(f"UTKFace Data Loaded: {len(X)} samples. Training: {len(X_train)}, Validation: {len(X_val)}")
    
    return (X_train, Y_age_train, Y_race_train), (X_val, Y_age_val, Y_race_val)


def load_fer2013(data_dir, target_size=TARGET_SIZE):
    fer_dir = os.path.join(data_dir, 'dataset', 'fer2013')
    
    # Emotion_map
    emotion_map = {'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3, 'sad': 4, 'surprise': 5, 'neutral': 6}
    num_classes = len(emotion_map)
    
    data_split_dir = {
        'train': os.path.join(fer_dir, 'train'),
        'val': os.path.join(fer_dir, 'test') 
    }
    
    X_train, y_train = [], []
    X_val, y_val = [], []
    
    def load_data_from_dir(split_path, X_list, y_list, split_name):
        file_count = 0
        loaded_count = 0
        for emotion_name, emotion_label in emotion_map.items():
            emotion_path = os.path.join(split_path, emotion_name)
            if not os.path.isdir(emotion_path):
                print(f"Warning: Directory {emotion_path} does not exist.")
                continue
            
            file_list = glob.glob(os.path.join(emotion_path, '*.jpg'))
            file_count += len(file_list)
            
            for file_path in file_list:
                try:
                    # Load image, convert into RGB và resize
                    img = Image.open(file_path).convert('RGB')
                    img = img.resize(target_size)
                    
                    img_array = np.array(img, dtype='float32') / 255.0 
                    
                    if img_array.shape != (*target_size, 3):
                        continue # Skip invalid shape
                        
                    X_list.append(img_array)
                    y_list.append(emotion_label)
                    loaded_count += 1
                except Exception as e:
                    continue
                
        # return numpy arrays
        X_array = np.array(X_list, dtype='float32')
        y_categorical = to_categorical(y_list, num_classes=num_classes)
        
        print(f"FER-2013 {split_name} Data Loaded: {len(X_array)}/{file_count} samples.")
        print(f"DEBUG FER-2013 {split_name} FINAL SHAPES: X:{X_array.shape}, Y:{y_categorical.shape}")

        return X_array, y_categorical

    # Load Training Data
    X_train, y_train = load_data_from_dir(data_split_dir['train'], X_train, y_train, 'Training')
    
    # Load Validation Data
    X_val, y_val = load_data_from_dir(data_split_dir['val'], X_val, y_val, 'Validation')

    return (X_train, y_train), (X_val, y_val)

        
    
    
    
    


    