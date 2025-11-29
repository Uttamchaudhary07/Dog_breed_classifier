rom tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pickle
import matplotlib.pyplot as plt

# Load saved model & labels
model = load_model("dog_cnn_small.h5")
with open("labels.pkl", "rb") as f:
    labels = pickle.load(f)

# Prediction function
def predict_dog(img_path):
    img = Image.open(img_path).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)  # predictions array
    breed_index = np.argmax(pred)    # best match
    confidence = np.max(pred)        # probability score
    return labels[breed_index], confidence, img


# Run prediction on uploaded file
file_name = list(uploaded.keys())[0]  # get uploaded image
predicted_breed, confidence, image = predict_dog(file_name)

# 🧼 Clean breed name
clean_breed = predicted_breed.split('-', 1)[-1]       # remove ID
clean_breed = clean_breed.replace('_', ' ').title()   # format name

# 🖼 Display Image + Prediction + Confidence
plt.imshow(image)
plt.axis('off')
plt.title(f"Predicted Breed: {clean_breed}\nConfidence: {confidence*100:.2f}%", fontsize=14)
plt.show()

# Plot training history
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.show()