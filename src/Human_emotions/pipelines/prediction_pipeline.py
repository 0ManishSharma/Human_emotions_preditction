
from tensorflow.keras.preprocessing import image
import numpy as np

class Prediction:
    def predict_image(self, image_path, model, classes):

        index_to_class = {v: k for k, v in classes.items()}

        img = image.load_img(image_path, target_size=(224,224))
        img = image.img_to_array(img)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)

        predicted_index = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0])) * 100

        return index_to_class[predicted_index], round(confidence, 2)

