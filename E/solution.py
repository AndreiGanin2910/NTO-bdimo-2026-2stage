""" Python 3.11.0

Выполните (для мака):
python3 -m pip install -r requirements.txt
python3 solution.py
"""

import numpy as np
import torch
from torch import nn

route = [(r, c) for r in range(4)
         for c in (range(4) if r % 2== 0 else range(3, -1, -1))]
movs = [13, 13, 13, 11, 12, 12, 12, 11, 13, 13, 13, 11, 12, 12, 12]

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(72, 32),
            nn.ReLU())

        self.compress = nn.Linear(32, 6, bias = False)
        self.hidden = nn.Linear(96, 128)
        self.ans = nn.Linear(128, 10)

    def forward(self, tiles):
        features = self.compress(self.cnn(tiles.reshape(-1, 1,7, 7)))
        return self.ans(self.hidden(features.reshape(-1,96)).relu())

def finish_prog(pref):
    moves = [[-2] *6 for i in range(16)]
    for step, move in enumerate(movs):
        moves[step][move-10] = 2
    command = [
        "subarray 0 0 1 96 112",
        "subarray 16 0 1 15 16",
        "subarray 15 0 1 0 1",
        "const 1 1", "-1",
        "prod 18 19",
        "add 15 20",
        "prod 21 17",
        "const 16 6",
        *(" ".join(map(str, row)) for row in moves),
        "mul 16 23",
        "add 3 5",
        "concat 22 24"]
    with open("model_fixed.fly", "w", encoding = "ascii", newline = "\n") as out:
        out.write(pref + "\n" + "\n".join(command) + "\n")

@torch.no_grad()
def export(model):
    lines = ["FLY1"]
    def rows(values):
        for row in values:
            lines.append(" ".join(format(float(x),".9g") for x in row))

    for name, value in model.cnn.state_dict().items():
        lines.append(f"cnn {name}")
        rows(value.numpy().reshape(1 if value.ndim== 1 else value.shape[0], -1))
    lines.append("program")
    next_ind = 2

    def op(name, *args):
        nonlocal next_ind
        lines.append(" ".join(map(str,(name,*args))))
        ind = next_ind
        next_ind +=1
        return ind

    def const(values):
        ind = op("const", *values.shape)
        rows(values)
        return ind

    def linear(source,weight, bias = None):
        value = op("mul", source, const(weight))
        return value if bias is None else op("add", value, const(bias[None, :]))

    shift = np.zeros((112, 112), dtype = np.float32)
    shift[np.arange(6, 96), np.arange(90)] = 1
    shift[np.arange(96, 111),np.arange(97, 112)] = 1
    shifted = linear(0, shift)

    insert = np.zeros((32, 112), dtype = np.float32)
    insert[:, 90: 96] = model.compress.weight.T.numpy()
    curr = linear(1, insert)
    memory = op("add",shifted, curr)

    hidden_weight = np.zeros((112, 128), dtype = np.float32)
    hidden_weight[: 96] = model.hidden.weight.T.numpy()
    hidden = op("relu", linear(memory, hidden_weight,model.hidden.bias.numpy()))
    linear(hidden,model.ans.weight.T.numpy(), model.ans.bias.numpy())

    finish_prog("\n".join(lines))

def train_model():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    with np.load("train.npz") as df:
        images = df["images"]
        labels = torch.from_numpy(df["labels"])

    tiles = torch.from_numpy(np.stack([images[:, 7*r:7*(r+1), 7*c:7*(c+1)] for r, c in route], axis = 1))
    tiles = tiles.float().div_(255)
    order = torch.randperm(len(labels))
    val, train = order[: len(order)//10], order[len(order)//10: ]

    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.002)
    criterion = nn.CrossEntropyLoss()
    best = -1

    for i in range(20):
        model.train()
        for ids in train[torch.randperm(len(train))].split(128):
            optimizer.zero_grad()
            logits = model(tiles[ids])
            loss = criterion(logits, labels[ids])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            corr = sum(
                (model(tiles[ids]).argmax(1) == labels[ids]).sum().item()
                for ids in val.split(128))

        if corr > best:
            best = corr
            export(model)

train_model()