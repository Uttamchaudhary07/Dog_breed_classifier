import tensorflow_datasets as tfds
import tensorflow as tf

dataset, info = tfds.load(
    'stanford_dogs',
    split=['train', 'test'],
    with_info=True,
    as_supervised=True  # Gives (image, label)
)

train_ds, test_ds = dataset
print(info)
import numpy as np

classes = info.features['label'].names
cols = 3  # Number of columns you want
rows = int(np.ceil(len(classes) / cols))

for i in range(rows):
    row = classes[i*cols:(i+1)*cols]
    print("\t".join(row))



IMG_SIZE = 224  # Required for MobileNetV2
BATCH_SIZE = 32

def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    return image, label

# Only take small number of samples
train_ds = train_ds.map(preprocess).take(2000).shuffle(500).batch(BATCH_SIZE)
test_ds  = test_ds.map(preprocess).take(500).batch(BATCH_SIZE)



