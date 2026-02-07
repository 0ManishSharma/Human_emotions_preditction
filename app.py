from src.Human_emotions.components.data_ingestion import DataIngestion
from src.Human_emotions.components.data_validation import DataValidation
from src.Human_emotions.components.model_tranier import ModelTrainer
if __name__ == "__main__":
    data_ingestion = DataIngestion()
    train_data,val_data,test_data,classes = data_ingestion.load_data()
    # data_validation = DataValidation()
    # data_validation.validate()
    Model_Trainer = ModelTrainer()
    Model_Trainer.train(train_data,val_data,classes)

    print("Model trainedsuccessfully")
