import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cpu")
criterion = nn.BCEWithLogitsLoss()


class ContinualMLP(nn.Module):
    def __init__(self, input_dim=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def train_model(model, X_train, y_train, optimizer, epochs=1,
                batch_size=32, ewc=None):
    model.train()
    model_device = next(model.parameters()).device
    X_tensor = torch.as_tensor(X_train, dtype=torch.float32, device=model_device)
    y_tensor = torch.as_tensor(y_train, dtype=torch.float32, device=model_device).reshape(-1)
    loader = DataLoader(TensorDataset(X_tensor, y_tensor),
                        batch_size=batch_size, shuffle=True)
    losses = []
    for _ in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            if ewc is not None:
                loss = loss + ewc.penalty(model)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses))


def predict_model(model, X):
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=model_device))
        return (logits >= 0).int().cpu().numpy()


class ReplayBuffer:
    def __init__(self, capacity=500, seed=42):
        if capacity < 1:
            raise ValueError("Capacity must be positive")
        self.capacity = capacity
        self.buffer = []
        self.total_seen = 0
        self.rng = np.random.default_rng(seed)

    def add(self, x, y):
        self.total_seen += 1
        observation = (np.array(x, dtype=np.float32).copy(), float(y))
        if len(self.buffer) < self.capacity:
            self.buffer.append(observation)
        else:
            index = self.rng.integers(0, self.total_seen)
            if index < self.capacity:
                self.buffer[index] = observation

    def add_batch(self, X, y):
        for x_i, y_i in zip(X, y):
            self.add(x_i, y_i)

    def sample(self, batch_size=32):
        if not self.buffer:
            raise ValueError("Replay buffer is empty")
        size = min(batch_size, len(self.buffer))
        indices = self.rng.choice(len(self.buffer), size=size, replace=False)
        samples = [self.buffer[i] for i in indices]
        return (np.stack([s[0] for s in samples]),
                np.array([s[1] for s in samples], dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class EWC:
    def __init__(self, model, X_reference, y_reference, importance=100):
        self.importance = importance
        self.optimal_parameters = {
            name: param.detach().clone() for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.fisher = self.calculate_fisher(model, X_reference, y_reference)

    def calculate_fisher(self, model, X_reference, y_reference):
        model_device = next(model.parameters()).device
        fisher = {name: torch.zeros_like(param) for name, param in model.named_parameters()
                  if param.requires_grad}
        model.eval()
        X_tensor = torch.as_tensor(X_reference, dtype=torch.float32, device=model_device)
        y_tensor = torch.as_tensor(y_reference, dtype=torch.float32, device=model_device).reshape(-1)
        for i in range(len(X_tensor)):
            model.zero_grad()
            loss = criterion(model(X_tensor[i:i+1]), y_tensor[i:i+1])
            loss.backward()
            for name, param in model.named_parameters():
                if name in fisher and param.grad is not None:
                    fisher[name] += param.grad.detach().square()
        for name in fisher:
            fisher[name] /= len(X_tensor)
        model.zero_grad()
        return fisher

    def penalty(self, model):
        penalty = torch.zeros((), device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in self.fisher:
                penalty += (self.fisher[name] *
                            (param-self.optimal_parameters[name]).square()).sum()
        return self.importance * penalty / 2
