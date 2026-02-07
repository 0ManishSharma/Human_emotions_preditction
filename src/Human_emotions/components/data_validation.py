from dataclasses import dataclass
import os


@dataclass
class DataValidationConfig:
    dataset_dir :str = "archive/train"

class DataValidation:
    def __init__(self):
        self.config = DataValidationConfig()

    def validate(self):
        
        if not os.path.exists(self.config.dataset_dir):
            raise FileNotFoundError(f'The folder is not exists')
        
        class_folders = os.listdir(self.config.dataset_dir)
        if class_folders == 0:
            raise ValueError("No class Folder found")
        

        for cls in class_folders:
            class_path = os.path.join(self.config.dataset_dir,cls)


            if not os.path.isdir(class_path):
                raise ValueError(f'{cls} is not  directory')
            
            images = os.listdir(class_path)

            if len(images) == 0:
                raise ValueError(f"{cls} : no images in this folder" )
        print("✅ Data Validation Successful")

        return True