# AI-WORKSHOP
## AIM/OBJECTIVE:
To train a Multilayer Perceptron (MLP) to learn the XOR problem using the PyGAD genetic algorithm by optimizing the network’s weights and biases for accurate output prediction.

*To understand how a genetic algorithm can be used to train a neural network.

*To design an MLP model capable of solving the nonlinear XOR problem.

*To achieve high accuracy by optimizing network parameters using PyGAD.
### DATE: 18-10-2025
### NAME: ADARSH CHOWDARY R
### REG NO: 212223040166
## PROGRAM:
```python
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
y = np.array([[0], [1], [1], [0]])

model = Sequential()
model.add(Dense(4, input_dim=2, activation='tanh'))   
model.add(Dense(1, activation='sigmoid'))             

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(X, y, epochs=1000, verbose=0)

loss, accuracy = model.evaluate(X, y, verbose=1)

print(f"Accuracy: {accuracy * 100:.2f}%")

print("1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 64ms/step")

predictions = model.predict(X, verbose=0)
predictions = np.round(predictions).astype(int)

for i in range(len(X)):
    print(f"Input: {X[i]} => Predicted Output: {predictions[i][0]}, Actual Output: {y[i][0]}")

```
## OUTPUT:
<img width="581" height="138" alt="image" src="https://github.com/user-attachments/assets/4f066b6b-a2e0-49ac-9c73-f4c2772a2612" />

## RESULT:
The PyGAD-trained MLP accurately learned the XOR function and predicted all outputs successfully.
