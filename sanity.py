import numpy as np, subprocess, sys, os
from experiment import load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "nn.exe" if sys.platform == "win32" else "nn")

if not os.path.exists(BIN):
    print(f"[!] Не найден {BIN}")
    print(f"    Соберите: g++ -O2 nn.cpp -o {'nn.exe' if sys.platform == 'win32' else 'nn'}")
    sys.exit(1)

if not os.path.exists(os.path.join(HERE, "weights.txt")):
    print("[!] Нет weights.txt - сначала запустите pretrain.py")
    sys.exit(1)

with open(os.path.join(HERE, "weights.txt")) as f:
    header = f.readline().strip()
print(f"weights.txt первая строка: {header!r}")
if header != "V2 784 128 10":
    print("[!] Заголовок не совпадает с ожидаемым 'V2 784 128 10'.")
    print("    Значит, pretrain.py был запущен с другим HIDDEN, либо weights.txt от старой версии.")
    print("    Перезапустите pretrain.py и пересоберите nn.exe.")
    sys.exit(1)

(Xtr, ytr), (Xte, yte) = load_mnist()
N_PER_CLASS = 100
idx = np.concatenate([np.where(yte == c)[0][:N_PER_CLASS] for c in range(10)])
print(f"Тестирую на {len(idx)} примерах (по {N_PER_CLASS} на класс)...")

p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, bufsize=1)

def read_until_hidden(collect_banner=False):
    pred = None
    banner = []
    while True:
        line = p.stdout.readline()
        if not line:
            return None, banner
        if collect_banner:
            banner.append(line.rstrip())
        if line.startswith("Ответ:"):
            pred = int(line.split()[1])
        if line.startswith("Скрытый слой"):
            return pred, banner

p.stdin.write(f"PREDICT {' '.join(['0']*784)}\n")
p.stdin.flush()
_, banner = read_until_hidden(collect_banner=True)

if any("Новая модель" in b for b in banner):
    print("[!] nn.exe НЕ ЗАГРУЗИЛ weights.txt - веса случайные.")
    print("    Проверьте по порядку:")
    print("    1) Заголовок weights.txt = 'V2 784 128 10' (это проверено выше)")
    print("    2) В nn.cpp: const int HIDDEN_SIZE = 128;")
    print("    3) nn.exe ПЕРЕСОБРАН после правки nn.cpp:")
    print(f"       g++ -O2 nn.cpp -o {'nn.exe' if sys.platform=='win32' else 'nn'}")
    p.kill()
    sys.exit(1)
else:
    print("Стартовый баннер чистый - weights.txt загрузился.")

correct = total = 0
try:
    for i, ex in enumerate(idx):
        vec = " ".join(f"{v:.3f}" for v in Xte[ex])
        p.stdin.write(f"PREDICT {vec}\n")
        p.stdin.flush()
        pred, _ = read_until_hidden()
        if pred is None:
            print(f"\n[!] Поток C++ закрылся на примере {i}")
            break
        total += 1
        if pred == yte[ex]:
            correct += 1
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(idx)}   acc = {correct/total*100:.1f}%")
finally:
    try:
        p.stdin.write("QUIT\n"); p.stdin.flush()
    except Exception:
        pass
    try:
        p.wait(timeout=5)
    except Exception:
        p.kill()

if total:
    print(f"\nИтог: {correct}/{total} = {correct/total*100:.2f}%")