import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ----- Activation Functions -----
def step(x):
    return np.where(x >= 0, 1, 0)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def binary_tanh(x):
    return np.where(x >= 0, 1, -1)

def bipolar_tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

# ----- Visualization -----
def plot_activation(func, name):
    x_vals = np.linspace(-10, 10, 400)
    y_vals = func(x_vals)
    fig, ax = plt.subplots()
    ax.plot(x_vals, y_vals)
    ax.set_title(f"{name} Activation Function")
    ax.set_xlabel("Input")
    ax.set_ylabel("Output")
    st.pyplot(fig)

# ----- Neural Network Layer -----
class SimpleNeuralNetwork:
    def __init__(self, n_inputs, n_hidden, activation_func, activation_name, epochs=10000, lr=0.1):
        self.lr = lr
        self.epochs = epochs
        self.activation_func = activation_func
        self.activation_name = activation_name
        # weights
        self.W1 = np.random.randn(n_inputs, n_hidden)
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = np.random.randn(n_hidden, 1)
        self.b2 = np.zeros((1, 1))

    def _activate(self, x):
        if self.activation_name == "sigmoid":
            return sigmoid(x)
        elif self.activation_name == "tanh":
            return bipolar_tanh(x)
        elif self.activation_name == "relu":
            return relu(x)
        else:
            return x

    def _activate_derivative(self, x):
        if self.activation_name == "sigmoid":
            s = sigmoid(x)
            return s * (1 - s)
        elif self.activation_name == "tanh":
            t = bipolar_tanh(x)
            return 1 - t ** 2
        elif self.activation_name == "relu":
            return np.where(x > 0, 1, 0)
        else:
            return np.ones_like(x)

    def fit(self, X, y):
        self.losses = []
        for epoch in range(self.epochs):
            # Forward
            z1 = X @ self.W1 + self.b1
            a1 = self._activate(z1)
            z2 = a1 @ self.W2 + self.b2
            a2 = sigmoid(z2)  # Output always sigmoid for binary
            # Loss (MSE)
            loss = np.mean((a2 - y) ** 2)
            self.losses.append(loss)
            # Backward
            d_a2 = 2 * (a2 - y) / y.shape[0]
            d_z2 = d_a2 * a2 * (1 - a2)
            d_W2 = a1.T @ d_z2
            d_b2 = np.sum(d_z2, axis=0, keepdims=True)
            d_a1 = d_z2 @ self.W2.T
            d_z1 = d_a1 * self._activate_derivative(z1)
            d_W1 = X.T @ d_z1
            d_b1 = np.sum(d_z1, axis=0, keepdims=True)

            self.W2 -= self.lr * d_W2
            self.b2 -= self.lr * d_b2
            self.W1 -= self.lr * d_W1
            self.b1 -= self.lr * d_b1

    def predict(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = self._activate(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = sigmoid(z2)  # Output always sigmoid
        return (a2 > 0.5).astype(int)

# ----- Streamlit App -----
st.title("Activation Functions and Neural Networks Lab")

st.header("1. Activation Function Visualization")

func_map = {
    "Step": (step, "Step"),
    "Sigmoid": (sigmoid, "Sigmoid"),
    "Binary Tanh": (binary_tanh, "Binary Tanh"),
    "Bipolar Tanh": (bipolar_tanh, "Bipolar (real) Tanh"),
    "ReLU": (relu, "ReLU"),
}
selected_functions = st.multiselect("Select activation functions to visualize:",
                                    list(func_map.keys()), default=["Step", "Sigmoid", "Bipolar Tanh", "ReLU"])
for fname in selected_functions:
    plot_activation(*func_map[fname])

st.header("2. Neural Network with Different Activation Functions")

activation_choices = {
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "ReLU": "relu"
}
act_choice = st.selectbox("Choose the hidden layer activation function:", list(activation_choices.keys()))

st.write("**XOR Dataset** used for binary classification")
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]])
y_xor = np.array([[0],[1],[1],[0]])

nn = SimpleNeuralNetwork(n_inputs=2, n_hidden=4,
                         activation_func=None,  # Not used directly (handled internally)
                         activation_name=activation_choices[act_choice],
                         epochs=5000, lr=0.1)
nn.fit(X_xor, y_xor)

st.subheader("Training Loss Curve")
fig, ax = plt.subplots()
ax.plot(nn.losses)
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_title(f"Loss Curve ({act_choice} activation in hidden layer)")
st.pyplot(fig)

st.subheader("Predictions and Accuracy")
preds = nn.predict(X_xor)
acc = np.mean(preds == y_xor)
st.markdown(f"**Prediction Results:**")
for inp, pred in zip(X_xor, preds):
    st.write(f"Input: {inp}, Predicted: {pred[0]}, Actual: {y_xor[X_xor.tolist().index(inp.tolist())][0]}")
st.markdown(f"**Accuracy:** {acc*100:.1f}%")
