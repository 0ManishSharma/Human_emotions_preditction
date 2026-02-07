from dataclasses import dataclass
from tensorflow.keras.preprocessing.image import ImageDataGenerator

@dataclass
class DataIngestionConfig:
    dataset_dir: str = "archive/train"
    testdataset_dir: str = "archive/test"

class DataIngestion:
    def __init__(self):
        self.config=DataIngestionConfig()
    def load_data(self):

        datagenerator = ImageDataGenerator(
            rescale = 1.0/255,
            horizontal_flip = True,
            zoom_range = 0.2,
            rotation_range = 10,
            validation_split =0.2,

        )
        test_datagen = ImageDataGenerator(
            rescale = 1.0/255
        )

        train_data = datagenerator.flow_from_directory(
            self.config.dataset_dir,
            target_size = (224,224),
            batch_size = 32,
            class_mode = "categorical",
            subset = "training",
            shuffle = True
        )
        val_data = datagenerator.flow_from_directory(
            self.config.dataset_dir,
            target_size = (224,224),
            batch_size = 32,
            class_mode = "categorical",
            subset = "validation",
            shuffle = True
        )

        test_data = test_datagen.flow_from_directory(
            self.config.testdataset_dir,
            target_size = (224,224),
            batch_size = 32,
            class_mode = "categorical",
            shuffle = True
        )

        print(f'length of train_data',len(train_data))
        print(f'length of val_data',len(val_data))
        print(f'length of test_data',len(test_data))
        print(f'Total classes',train_data.class_indices)

        return train_data,val_data,test_data,train_data.class_indices
