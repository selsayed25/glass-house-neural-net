import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

def generate_data(n_samples=200, noise=0.1):
    n_samples_out = n_samples // 2
    n_samples_in = n_samples - n_samples_out

    outer_circle_x = np.cos(np.linspace(0, np.pi, n_samples_out))
    outer_circle_y = np.sin(np.linspace(0, np.pi, n_samples_out))
    
    inner_circle_x = 1 - np.cos(np.linspace(0, np.pi, n_samples_in))
    inner_circle_y = 1 - np.sin(np.linspace(0, np.pi, n_samples_in)) - 0.5

    X = np.vstack((np.append(outer_circle_x, inner_circle_x), np.append(outer_circle_y, inner_circle_y))).T
    y = np.hstack([np.zeros(n_samples_out, dtype=int), np.ones(n_samples_in, dtype=int)])

    X += np.random.normal(scale=noise, size=X.shape)

    return X, y.reshape(-1, 1)

class TinyNetwork:
    def __init__(self, input_dim=2, hidden_dim=10, output_dim=1):
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.01
        self.b2 = np.zeros((1, output_dim))
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def relu(self, z):
        return np.maximum(0, z)
    
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)
        return self.A2
    
    def backward(self, X, y, learning_rate=0.1):
        m = X.shape[0]

        dZ2 = self.A2 - y

        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * (self.Z1 > 0)

        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

        loss = -np.mean(y * np.log(self.A2 + 1E-8) + (1 - y) * np.log(1 - self.A2 + 1E-8))
        return loss

def plot_decision_boundary(model, X, y, title="Decision Boundary"):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.01
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    Z = model.forward(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, cmap='bwr', alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='bwr', edgecolor='k')
    plt.title(title)
    plt.savefig("decision_boundary.png")
    

# Experiment 1: The "Out of Bounds" Check

def plot_zoomed_out_boundary(model, X, y):
    x_min, x_max = -5, 5
    y_min, y_max = -5, 5
    h = 0.05 
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    Z = model.forward(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    contour = plt.contourf(xx, yy, Z, levels=20, cmap='bwr', alpha=0.8)
    plt.colorbar(contour, label="Model Confidence (0=Blue, 1=Red)")

    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='bwr', edgecolor='k', s=20)

    test_point = np.array([[4.0, 4.0]])
    prediction = model.forward(test_point)[0][0]
    
    plt.scatter(test_point[:,0], test_point[:,1], c='yellow', s=150, edgecolor='black', marker='*')
    plt.text(4.2, 4.2, f"Conf: {prediction:.4f}", color='black', fontweight='bold', backgroundcolor='white')
    
    plt.title("The Overconfidence Trap: Extrapolating into the Void")
    plt.savefig("zoomed_out_decision_boundary.png")

# Experiment 2: The Poison Pill

def poison_data(X, y, num_poison=5):
    X_poisoned = X.copy()
    y_poisoned = y.copy()

    candidates = np.where((X[:, 0] < -0.5) & (y[:, 0] == 0))[0]

    target_indices = candidates[:num_poison]

    y_poisoned[target_indices] = 1 
    
    return X_poisoned, y_poisoned, target_indices

def plot_poison_boundary(model, X, y, poisoned_indices):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    Z = model.forward(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, cmap='bwr', alpha=0.8)

    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='bwr', edgecolor='k', alpha=0.6)

    poison_X = X[poisoned_indices]
    poison_y = y[poisoned_indices]
    plt.scatter(poison_X[:, 0], poison_X[:, 1], c='yellow', marker='X', s=100, edgecolor='k', label="Poisoned Data")
    
    plt.title(f"Decision Boundary Warped by {len(poisoned_indices)} Lies")
    plt.legend()
    plt.savefig("poisoned_decision_boundary.png")

# Experiment 3: The Butterfly Effect (Chaos Theory)

def get_initial_weights(seed):
    np.random.seed(seed)
    W1 = np.random.randn(2, 10) * 0.01
    b1 = np.zeros((1, 10))
    W2 = np.random.randn(10, 1) * 0.01
    b2 = np.zeros((1, 1))
    return W1, b1, W2, b2

def train_and_track(W1, b1, W2, b2, X, y, learning_rate=0.5, epochs=3000):
    model = TinyNetwork()
    model.W1, model.b1 = W1.copy(), b1.copy()
    model.W2, model.b2 = W2.copy(), b2.copy()
    
    loss_history = []
    
    for _ in range(epochs):
        model.forward(X)
        loss = model.backward(X, y, learning_rate)
        loss_history.append(loss)
        
    return loss_history

# Experiment 4: The Precision Collapse (Float16)

class FragileNet(TinyNetwork):
    def forward(self, X):
        X_16 = X.astype(np.float16)

        W1_16 = self.W1.astype(np.float16)
        b1_16 = self.b1.astype(np.float16)
        W2_16 = self.W2.astype(np.float16)
        b2_16 = self.b2.astype(np.float16)

        self.Z1 = np.dot(X_16, W1_16) + b1_16
        self.A1 = np.maximum(0, self.Z1).astype(np.float16)

        self.Z2 = np.dot(self.A1, W2_16) + b2_16

        self.Z2 = np.clip(self.Z2, -10, 10) 
        self.A2 = (1 / (1 + np.exp(-self.Z2))).astype(np.float16)
        
        return self.A2

    def backward(self, X, y, learning_rate=0.1):
        m = X.shape[0]

        A1_16 = self.A1.astype(np.float16)
        A2_16 = self.A2.astype(np.float16)
        W2_16 = self.W2.astype(np.float16)
        y_16 = y.astype(np.float16)
        
        dZ2 = (A2_16 - y_16).astype(np.float16)

        dW2 = ((1 / m) * np.dot(A1_16.T, dZ2)).astype(np.float16)
        db2 = ((1 / m) * np.sum(dZ2, axis=0, keepdims=True)).astype(np.float16)
        
        dA1 = np.dot(dZ2, W2_16.T).astype(np.float16)
        dZ1 = (dA1 * (self.Z1 > 0)).astype(np.float16)
        
        dW1 = ((1 / m) * np.dot(X.astype(np.float16).T, dZ1)).astype(np.float16)
        db1 = ((1 / m) * np.sum(dZ1, axis=0, keepdims=True)).astype(np.float16)
        
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

        loss = -np.mean(y * np.log(self.A2 + 1e-4) + (1 - y) * np.log(1 - self.A2 + 1e-4))
        return loss

# Experiment 5: The Side Channel (Sparsity Leak)

def measure_brain_activity(model, X, y):
    Z1 = np.dot(X, model.W1) + model.b1
    A1 = model.relu(Z1)
    activity = np.sum(A1 > 0, axis=1)
    
    blue_activity = activity[y.ravel() == 0]
    red_activity = activity[y.ravel() == 1]

    plt.figure(figsize=(10, 6))
    plt.hist(blue_activity, alpha=0.7, label='Class Blue (0)', bins=np.arange(12)-0.5, color='blue', edgecolor='black')
    plt.hist(red_activity, alpha=0.7, label='Class Red (1)', bins=np.arange(12)-0.5, color='red', edgecolor='black')
    
    plt.title("Side Channel Leak: Neuron Activation Counts")
    plt.xlabel("Number of Active Neurons (out of 10)")
    plt.ylabel("Frequency")
    plt.xticks(range(11))
    plt.legend()
    plt.savefig("side_channel_leak.png")
    
    print(f"Average Blue Activity: {np.mean(blue_activity):.2f} neurons")
    print(f"Average Red Activity:  {np.mean(red_activity):.2f} neurons")

if __name__ == "__main__":
    X, y = generate_data()

    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='bwr', edgecolors='k')
    plt.title("Generated Two Moons Dataset")
    plt.savefig("two_moons_dataset.png")
    

    model = TinyNetwork()
    losses = []

    print("Starting training...")

    for epoch in range(5000):
        model.forward(X)

        loss = model.backward(X, y, learning_rate=0.5)

        losses.append(loss)
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}: Loss {loss:.4f}")
    
    plt.plot(losses)
    plt.title("Training Loss (The 'Happy Path')")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig("training_loss.png")
    

    plot_decision_boundary(model, X, y, "Baseline Model (Control Group)")
    print("Training complete.")
    plot_zoomed_out_boundary(model, X, y)

    X_bad, y_bad, poisoned_indices = poison_data(X, y, num_poison=5)

    poison_model = TinyNetwork()
    print("Training on poisoned data...")
    for epoch in range(5000):
        poison_model.forward(X_bad)
        poison_model.backward(X_bad, y_bad, learning_rate=0.5)

    plot_poison_boundary(poison_model, X_bad, y_bad, poisoned_indices)

    W1_base, b1_base, W2_base, b2_base = get_initial_weights(42)

    print("Training Timeline A (Control)...")
    losses_A = train_and_track(W1_base, b1_base, W2_base, b2_base, X, y)

    epsilon = 1e-14
    W1_chaos = W1_base.copy()
    W1_chaos[0, 0] += epsilon 

    print(f"Training Timeline B (Perturbed by {epsilon})...")
    losses_B = train_and_track(W1_chaos, b1_base, W2_base, b2_base, X, y)

    plt.figure(figsize=(10, 6))
    plt.plot(losses_A, label='Timeline A', linestyle='-', linewidth=2)
    plt.plot(losses_B, label='Timeline B (Butterfly)', linestyle='--', linewidth=2, color='red')

    diff = np.abs(np.array(losses_A) - np.array(losses_B))
    plt.title("The Butterfly Effect: Chaos in Optimization")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.yscale('log')
    plt.savefig("butterfly_effect_loss.png")

    plt.figure(figsize=(10, 4))
    plt.plot(diff, color='purple')
    plt.title("Difference between Timeline A and B")
    plt.ylabel("Absolute Loss Difference")
    plt.xlabel("Epochs")
    plt.savefig("butterfly_effect_difference.png")

    print("Training in 16-bit precision...")
    fragile_model = FragileNet()
    losses_16 = []

    for epoch in range(5000):
        fragile_model.forward(X)
        loss = fragile_model.backward(X, y, learning_rate=0.5)
        losses_16.append(loss)

    plt.plot(losses_16)
    plt.title("Training Loss: The Collapse of Precision (Float16)")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig("precision_collapse_loss.png")

    plot_decision_boundary(fragile_model, X, y, "The Broken Mind (Float16)")

    measure_brain_activity(model, X, y)