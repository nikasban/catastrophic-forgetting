import numpy as np, os, time
from experiment import load_mnist

HIDDEN = 128
EPOCHS = 20
BATCH  = 64
LR     = 1e-3
SEED   = 0
OUT    = "weights.txt"
BACKUP = "weights_pretrained.txt"


def save_weights_v2(model, path, hidden):
    W0, b0 = model.p['W0'], model.p['b0']
    W1, b1 = model.p['W1'], model.p['b1'] 
    with open(path, 'w') as f:
        f.write(f"V2 784 {hidden} 10\n")
        np.savetxt(f, W0.T, fmt='%.8f')
        np.savetxt(f, b0.reshape(1, -1), fmt='%.8f')
        np.savetxt(f, W1.T, fmt='%.8f')
        np.savetxt(f, b1.reshape(1, -1), fmt='%.8f')


class MLPAdam:
    def __init__(self, sizes, lr=1e-3, seed=0):
        rng = np.random.RandomState(seed)
        self.p = {}
        for i in range(len(sizes) - 1):
            self.p[f'W{i}'] = (rng.randn(sizes[i], sizes[i+1]) * np.sqrt(2.0 / sizes[i])).astype(np.float32)
            self.p[f'b{i}'] = np.zeros(sizes[i+1], np.float32)
        self.n_layers = len(sizes) - 1
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.b1, self.b2, self.eps = 0.9, 0.999, 1e-8

    def forward(self, x):
        self.a = [x]; h = x
        for i in range(self.n_layers - 1):
            h = np.maximum(0, h @ self.p[f'W{i}'] + self.p[f'b{i}'])
            self.a.append(h)
        return h @ self.p[f'W{self.n_layers-1}'] + self.p[f'b{self.n_layers-1}']

    def predict(self, x):
        return self.forward(x).argmax(1)

    def train_batch(self, x, y):
        logits = self.forward(x)
        z = logits - logits.max(1, keepdims=True)
        e = np.exp(z)
        g = e / e.sum(1, keepdims=True)
        g[np.arange(len(y)), y] -= 1
        g /= len(y)
        self.t += 1
        for i in range(self.n_layers - 1, -1, -1):
            dW = self.a[i].T @ g
            db = g.sum(0)
            for k, grad in [(f'W{i}', dW), (f'b{i}', db)]:
                self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grad
                self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grad * grad
                mhat = self.m[k] / (1 - self.b1 ** self.t)
                vhat = self.v[k] / (1 - self.b2 ** self.t)
                self.p[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
            if i > 0:
                g = (g @ self.p[f'W{i}'].T) * (self.a[i] > 0)


def main():
    print("Загружаю MNIST...")
    (Xtr, ytr), (Xte, yte) = load_mnist()
    print(f"Train: {len(Xtr)}, Test: {len(Xte)}")
    print(f"HIDDEN={HIDDEN}, EPOCHS={EPOCHS}, BATCH={BATCH}, LR={LR}")

    model = MLPAdam([784, HIDDEN, 10], lr=LR, seed=SEED)
    rng = np.random.RandomState(SEED)
    n = len(Xtr)
    best_acc = 0.0

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        lr_now = LR * 0.5 * (1 + np.cos(np.pi * (ep - 1) / EPOCHS))
        model.lr = max(lr_now, 1e-5)

        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = idx[s:s+BATCH]
            model.train_batch(Xtr[b], ytr[b])

        acc = (model.predict(Xte) == yte).mean()
        print(f"epoch {ep:2d}/{EPOCHS}  lr={model.lr:.5f}  acc={acc*100:.2f}%  ({time.time()-t0:.1f}s)")

        if acc > best_acc:
            best_acc = acc
            save_weights_v2(model, OUT, HIDDEN)
            save_weights_v2(model, BACKUP, HIDDEN)

    print(f"\nЛучшая точность: {best_acc*100:.2f}%")
    print(f"Сохранено: {OUT} и {BACKUP}")
    print("Запускайте start.py - сеть стартует уже обученной.")


if __name__ == "__main__":
    main()