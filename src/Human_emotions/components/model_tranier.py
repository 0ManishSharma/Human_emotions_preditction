from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,Dense,Flatten,Dropout,GlobalAveragePooling2D
import os
from dataclasses import dataclass
from tensorflow.keras.applications import MobileNetV2

@dataclass
class ModelTrainerConfig:
    model_file_path = os.path.join("artifacts","model.h5")

class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()
        os.makedirs(os.path.dirname(self.config.model_file_path),exist_ok=True)
    def build_model (self,num_classes):
        base_model = MobileNetV2(
            weights = "imagenet",
            include_top = False,
            input_shape = (224,224,3)
        )
        base_model.trainable = False
        model = Sequential()

        model.add(base_model)
        model.add(Flatten())
        model.add(Dense(128,activation = "relu"))
        model.add(Dropout(0.4))
        model.add(Dense(num_classes,activation="softmax"))

        return model

    def train(self,train_data,val_data,classes):
        num_classes = len(classes)
        model = self.build_model(num_classes)

        model.compile(
            optimizer = "adam",
            loss = "categorical_crossentropy",
            metrics = ['accuracy']
        )
        model.fit(
            train_data,
            validation_data = val_data,
            epochs = 15,

        )
        model.save(self.config.model_file_path)
        