#TASK1 foundations of AI
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import numpy as np

# Load MNIST DAtaset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print("Training data shape:", x_train.shape)
print("Test data shape:", x_test.shape)

#Preprocess data 
x_train = x_train.reshape(-1, 28*28).astype("float32") /255
x_test = x_test.reshape(-1, 28*28).astype("float32") /255

#encode labels
y_train = to_categorical(y_train, 10) //test 
y_test = to_categorical(y_test, 10)

#Building the neural network model
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#Train the model
model.fit(x_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

#Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

#Example prediction
sample = x_test[0].reshape(1, 784)
prediction = model.predict(sample)
print(f"Predicted digit:", np.argmax(prediction))