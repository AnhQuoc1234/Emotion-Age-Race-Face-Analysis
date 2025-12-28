from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.optimizers import Adam

#Input Shape
INPUT_SHAPE = (128, 128, 3) 

# --- Emotion Classification ---

def build_emotion_model(input_shape=INPUT_SHAPE, num_emotions=7, learning_rate=1e-4):
    # BackBone Model
    base_model = MobileNetV2(
        weights='imagenet',       
        include_top=False,   
        input_shape=input_shape   
    )

    for layer in base_model.layers:
        layer.trainable = False
        
    # Head for emotion classification
    x = base_model.output
    x = GlobalAveragePooling2D()(x) 
    
    # Dense Layers for Emotion Classification
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    emotion_output = Dense(num_emotions, activation='softmax', name='emotion_output')(x)
    
    model = Model(inputs=base_model.input, outputs=emotion_output)
    
    # Compile Model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# --- Age and Race Multi-Task Model ---

def build_age_race_multitask_model(input_shape=INPUT_SHAPE, num_races=5, learning_rate=1e-4):

    # BackBone Model
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    for layer in base_model.layers:
        layer.trainable = False
        

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    
    #Shared Layers
    shared_dense = Dense(1024, activation='relu')(x)
    shared_dense = Dropout(0.5)(shared_dense)
    
    
    # Head 1: Age Regression
    age_head = Dense(128, activation='relu')(shared_dense)
    age_output = Dense(1, activation='linear', name='age_output')(age_head)
    
    
    # Head 2 : Race Classification
    race_head = Dense(128, activation='relu')(shared_dense)
    race_output = Dense(num_races, activation='softmax', name='race_output')(race_head)
    
    
    # Multi Task Model
    model = Model(
        inputs=base_model.input, 
        outputs=[age_output, race_output] 
    )
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            'age_output': 'mse', 
            'race_output': 'categorical_crossentropy'
        },
        loss_weights={
            'age_output': 1.0, 
            'race_output': 1.0
        },
        metrics={
            'age_output': ['mae'],
            'race_output': ['accuracy']
        }
    )
    
    return model

