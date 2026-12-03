import numpy as np, matplotlib.pyplot as plt, os, urllib.request, gzip, json

def load_mnist(cache='./mnist'):
    os.makedirs(cache, exist_ok=True)
    urls = {
        'tr_x': 'https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz',
        'tr_y': 'https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz',
        'te_x': 'https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz',
        'te_y': 'https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz',
    }
    paths = {}
    for k, u in urls.items():
        p = os.path.join(cache, k + '.gz')
        if not os.path.exists(p):
            print('download', k); urllib.request.urlretrieve(u, p)
        paths[k] = p
    def read(path, img):
        data = gzip.open(path, 'rb').read()
        if img:
            n = int.from_bytes(data[4:8], 'big'); r = int.from_bytes(data[8:12], 'big')
            return np.frombuffer(data[16:], np.uint8).reshape(n, r*r).astype(np.float32)/255.
        return np.frombuffer(data[8:], np.uint8)
    return ((read(paths['tr_x'],1), read(paths['tr_y'],0)),
            (read(paths['te_x'],1), read(paths['te_y'],0)))

class MLP:
    def __init__(self, sizes, lr=0.01, seed=0):
        rng = np.random.RandomState(seed)
        self.p = {}
        for i in range(len(sizes)-1):
            self.p[f'W{i}'] = (rng.randn(sizes[i], sizes[i+1]) * np.sqrt(2./sizes[i])).astype(np.float32)
            self.p[f'b{i}'] = np.zeros(sizes[i+1], np.float32)
        self.lr, self.n_layers = lr, len(sizes)-1

    def forward(self, x):
        self.a = [x]; h = x
        for i in range(self.n_layers-1):
            h = np.maximum(0, h @ self.p[f'W{i}'] + self.p[f'b{i}'])
            self.a.append(h)
        return h @ self.p[f'W{self.n_layers-1}'] + self.p[f'b{self.n_layers-1}']

    def predict(self, x): return self.forward(x).argmax(1)

    def train_batch(self, x, y, freeze_layers=0):
        logits = self.forward(x)
        z = logits - logits.max(1, keepdims=True); e = np.exp(z)
        g = e / e.sum(1, keepdims=True)
        g[np.arange(len(y)), y] -= 1; g /= len(y)
        for i in range(self.n_layers-1, -1, -1):
            dW = self.a[i].T @ g; db = g.sum(0)
            if i >= freeze_layers:
                self.p[f'W{i}'] -= self.lr * dW
                self.p[f'b{i}'] -= self.lr * db
            if i > 0:
                g = (g @ self.p[f'W{i}'].T) * (self.a[i] > 0)

def train_chunk(model, X, y, epochs, bs=10, freeze=0, seed=0):
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), bs):
            b = idx[s:s+bs]; model.train_batch(X[b], y[b], freeze)

def eval_per_class(model, Xte, yte):
    pred = model.predict(Xte)
    return np.array([(pred[yte==c] == yte[yte==c]).mean() for c in range(10)])

def run_blocked(Xtr, ytr, Xte, yte, n=100, epochs=3, lr=0.01, freeze=0, replay=0, seed=0):
    model = MLP([784,128,10], lr=lr, seed=seed)
    R, buf_X, buf_y = [], [], []
    for c in range(10):
        mask = ytr == c
        Xc, yc = Xtr[mask][:n], ytr[mask][:n]
        if replay and buf_X:
            rX, ry = np.vstack(buf_X), np.concatenate(buf_y)
            Xc, yc = np.vstack([Xc, rX]), np.concatenate([yc, ry])
        train_chunk(model, Xc, yc, epochs, freeze=freeze, seed=seed*100+c)
        if replay:
            buf_X.append(Xtr[mask][:replay]); buf_y.append(ytr[mask][:replay])
        R.append(eval_per_class(model, Xte, yte))
    return np.array(R)

def run_random(Xtr, ytr, Xte, yte, n=100, epochs=3, lr=0.01, seed=0):
    model = MLP([784,128,10], lr=lr, seed=seed)
    idx = np.random.RandomState(seed).permutation(len(Xtr))[:10*n]
    X, y = Xtr[idx], ytr[idx]
    R = []
    for c in range(10):
        train_chunk(model, X[c*n:(c+1)*n], y[c*n:(c+1)*n], epochs, seed=seed*100+c)
        R.append(eval_per_class(model, Xte, yte))
    return np.array(R)

def run_cyclic(Xtr, ytr, Xte, yte, n=100, epochs=3, cycles=3, lr=0.01, seed=0):
    model = MLP([784,128,10], lr=lr, seed=seed)
    R = []
    for cy in range(cycles):
        for c in range(10):
            mask = ytr == c
            train_chunk(model, Xtr[mask][:n], ytr[mask][:n], epochs, seed=seed*100+cy*10+c)
            R.append(eval_per_class(model, Xte, yte))
    return np.array(R)

def forgetting(R, n_tasks=10):
    return float(np.mean([R[:, i].max() - R[-1, i] for i in range(n_tasks)]))

def bwt(R, n_tasks=10):
    return float(np.mean([R[-1, i] - R[i, i] for i in range(n_tasks)]))

def plot_trajectory(R, title, path):
    plt.figure(figsize=(10,6))
    for c in range(R.shape[1]):
        plt.plot(range(len(R)), R[:, c], marker='o', label=f'{c}')
    plt.xlabel('Индекс шага обучения'); plt.ylabel('Accuracy на класс')
    plt.title(title); plt.legend(ncol=2, fontsize=9); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()

if __name__ == '__main__':
    (Xtr, ytr), (Xte, yte) = load_mnist()
    os.makedirs('results', exist_ok=True)

    configs = {
        'blocked':  lambda: run_blocked(Xtr, ytr, Xte, yte),
        'random':   lambda: run_random(Xtr, ytr, Xte, yte),
        'cyclic':   lambda: run_cyclic(Xtr, ytr, Xte, yte),
        'blocked_replay': lambda: run_blocked(Xtr, ytr, Xte, yte, replay=20),
        'blocked_freeze': lambda: run_blocked(Xtr, ytr, Xte, yte, freeze=1),
        'blocked_lr001':  lambda: run_blocked(Xtr, ytr, Xte, yte, lr=0.001),
    }

    summary = {}
    for name, fn in configs.items():
        print('===', name)
        R = fn()
        np.savetxt(f'results/{name}.csv', R, delimiter=',', fmt='%.4f')
        plot_trajectory(R, f'{name}: accuracy по классам', f'results/{name}.png')
        summary[name] = {'forgetting': forgetting(R), 'bwt': bwt(R), 'final_acc': float(R[-1].mean())}
        print(summary[name])

    with open('results/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print('\nГотово. Смотри results/')