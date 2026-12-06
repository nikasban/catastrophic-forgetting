import tkinter as tk
import subprocess
import threading
import sys
import math
import os

GRID = 28
CELL = 10
CANVAS = GRID * CELL

if getattr(sys, "frozen", False):
    HERE = os.path.dirname(sys.executable)
else:
    HERE = os.path.dirname(os.path.abspath(__file__))

BIN = os.path.join(HERE, "nn.exe")

BASE_LR  = 0.01
SMALL_LR = 0.001


class App:
    def __init__(self, root):
        self.root = root
        root.title("Нарисуй цифру")
        root.resizable(False, False)

        self.canvas = tk.Canvas(root, width=CANVAS, height=CANVAS,
                                bg="black", highlightthickness=1,
                                highlightbackground="gray")
        self.canvas.pack(padx=6, pady=6)

        self.grid = [[0.0] * GRID for _ in range(GRID)]
        self.drawing = False
        self.last_x = None
        self.last_y = None

        self.canvas.bind("<Button-1>", self.on_down)
        self.canvas.bind("<B1-Motion>", self.on_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_up)

        self.target_label = tk.Label(root, text="Режим проверки",
                                    font=("Arial", 18, "bold"), fg="gray")
        self.target_label.pack(pady=(4, 2))

        self.auto_mode = tk.BooleanVar(value=False)
        tk.Checkbutton(root, text="Авто-обучение по порядку 0→9",
                    variable=self.auto_mode,
                    font=("Arial", 11),
                    command=self.on_auto_toggle).pack(pady=(0, 4))

        methods = tk.LabelFrame(root, text="Методы борьбы с забыванием",
                                font=("Arial", 10))
        methods.pack(pady=(0, 4), padx=6, fill=tk.X)

        self.replay_var = tk.BooleanVar(value=False)
        tk.Checkbutton(methods, text="Replay-буфер (до 20 на класс)",
                    variable=self.replay_var, font=("Arial", 10),
                    command=self.on_methods_toggle).pack(anchor="w")

        self.freeze_var = tk.BooleanVar(value=False)
        tk.Checkbutton(methods, text="Заморозка 1-го слоя (784→128)",
                    variable=self.freeze_var, font=("Arial", 10),
                    command=self.on_methods_toggle).pack(anchor="w")

        self.small_lr_var = tk.BooleanVar(value=False)
        tk.Checkbutton(methods, text="Уменьшить lr (0.01 до 0.001)",
                    variable=self.small_lr_var, font=("Arial", 10),
                    command=self.on_methods_toggle).pack(anchor="w")

        self.methods_label = tk.Label(root, text="Методы: выкл",
                                    font=("Arial", 9), fg="gray")
        self.methods_label.pack(pady=(0, 4))

        btns = tk.Frame(root)
        btns.pack(pady=(0, 4))
        self.digit_buttons = []
        self.default_bg = None
        for i in range(10):
            b = tk.Button(btns, text=str(i), width=3,
                        command=lambda l=i: self.on_digit_button(l))
            b.pack(side=tk.LEFT, padx=1)
            self.digit_buttons.append(b)
            if self.default_bg is None:
                self.default_bg = b.cget("bg")

        tk.Button(root, text="Очистить", command=self.clear).pack(pady=(0, 4))
        tk.Button(root, text="Сохранить рисунок",
            command=self.save_sample).pack(pady=(0, 4))

        tk.Button(root, text="Загрузить тот же рисунок",
            command=self.load_sample).pack(pady=(0, 4))
        tk.Button(root, text="↺ Восстановить предобученные веса",
        command=self.on_restore).pack(pady=(0, 4))
        self.counter_label = tk.Label(root, text="Обучено: 0 примеров",
                                    font=("Arial", 10))
        self.counter_label.pack(pady=(0, 6))

        self.selected_label = None
        self.train_counts = [0] * 10

        print(f"[Py] запускаю: {BIN}")
        self.proc = subprocess.Popen(
            [BIN],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=HERE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        threading.Thread(target=self.read_loop, args=(self.proc.stdout, "OUT"), daemon=True).start()
        threading.Thread(target=self.read_loop, args=(self.proc.stderr, "ERR"), daemon=True).start()

        self._send_cmd("SET_REPLAY", "0")
        self._send_cmd("SET_FREEZE", "0")
        self._send_cmd("SET_LR", str(BASE_LR))

    def read_loop(self, stream, tag):
        for line in iter(stream.readline, ""):
            print(f"[{tag}] {line}", end="", flush=True)
        print(f"[{tag}] поток закрыт (C++ завершился)")

    def on_methods_toggle(self):
        self._send_cmd("SET_REPLAY", "1" if self.replay_var.get() else "0")
        self._send_cmd("SET_FREEZE", "1" if self.freeze_var.get() else "0")
        self._send_cmd("SET_LR", str(SMALL_LR if self.small_lr_var.get() else BASE_LR))
        parts = []
        if self.replay_var.get():   parts.append("replay")
        if self.freeze_var.get():   parts.append("freeze")
        if self.small_lr_var.get(): parts.append("lr=0.001")
        self.methods_label.config(text="Методы: " + (", ".join(parts) if parts else "выкл"))

    def _send_cmd(self, cmd, value):
        if self.proc.poll() is not None:
            print(f"[!] C++ уже мёртв, не могу отправить {cmd}")
            return
        try:
            self.proc.stdin.write(f"{cmd} {value}\n")
            self.proc.stdin.flush()
        except Exception as e:
            print(f"[!] Ошибка отправки {cmd}: {e}")

    def on_auto_toggle(self):
        if self.auto_mode.get():
            if self.selected_label is None:
                self.selected_label = 0
        self.update_ui()

    def on_digit_button(self, label):
        if self.auto_mode.get():
            self.selected_label = label
            self.update_ui()
        else:
            if self.is_empty():
                print("[Py] холст пустой - нечего обучать")
                return
            self._send("TRAIN", label)
            self.train_counts[label] += 1
            self.update_counter()
            self.clear()
    def on_restore(self):
        backup = os.path.join(HERE, "weights_pretrained.txt")
        target = os.path.join(HERE, "weights.txt")
        if not os.path.exists(backup):
            print(f"[!] Не найден {backup} - сначала запустите pretrain.py")
            return
        try:
            with open(backup, "rb") as src, open(target, "wb") as dst:
                dst.write(src.read())
            self._send_cmd("RELOAD", "")
            self.train_counts = [0] * 10
            self.update_counter()
            self.selected_label = 0 if self.auto_mode.get() else None
            self.update_ui()
            print("[+] Веса восстановлены из предобученных, счётчики сброшены")
        except Exception as e:
            print(f"[!] Ошибка восстановления: {e}")
    def update_ui(self):
        for i, b in enumerate(self.digit_buttons):
            if self.auto_mode.get() and self.selected_label == i:
                b.config(bg="yellow")
            else:
                b.config(bg=self.default_bg)

        if self.auto_mode.get() and self.selected_label is not None:
            total = sum(self.train_counts)
            round_num = total // 10 + 1
            self.target_label.config(
                text=f"Рисуй: {self.selected_label}   (раунд {round_num})",
                fg="black"
            )
        else:
            self.target_label.config(text="Режим проверки", fg="gray")

    def update_counter(self):
        total = sum(self.train_counts)
        parts = [f"{i}×{c}" for i, c in enumerate(self.train_counts) if c > 0]
        text = f"Обучено: {', '.join(parts)}  (всего {total})" if parts else "Обучено: 0 примеров"
        self.counter_label.config(text=text)

    def on_down(self, e):
        self.drawing = True
        self.last_x, self.last_y = e.x, e.y
        self.paint_line(e.x, e.y, e.x, e.y)
        self.canvas.create_oval(e.x - CELL/2, e.y - CELL/2,
                                e.x + CELL/2, e.y + CELL/2,
                                fill="white", outline="white")

    def on_move(self, e):
        if not self.drawing: return
        self.canvas.create_line(self.last_x, self.last_y, e.x, e.y,
                                fill="white", width=CELL, capstyle=tk.ROUND)
        self.paint_line(self.last_x, self.last_y, e.x, e.y)
        self.last_x, self.last_y = e.x, e.y

    def on_up(self, e):
        self.drawing = False
        if self.auto_mode.get() and self.selected_label is not None:
            if self.is_empty():
                return
            label = self.selected_label
            print(f"[Py] авто-обучение: TRAIN {label}")
            self._send("TRAIN", label)
            self.train_counts[label] += 1
            self.selected_label = (self.selected_label + 1) % 10
            self.update_counter()
            self.update_ui()
            self.clear()
        else:
            self.send_predict()

    def paint_line(self, x0, y0, x1, y1):
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(dist / (CELL / 2)))
        for s in range(steps + 1):
            t = s / steps
            self.paint_blob(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)

    def paint_blob(self, x, y):
        cx = int(x // CELL); cy = int(y // CELL)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                gx, gy = cx + dx, cy + dy
                if 0 <= gx < GRID and 0 <= gy < GRID:
                    d = math.hypot(dx, dy)
                    v = max(0.0, 1.0 - d / 2.0)
                    self.grid[gy][gx] = max(self.grid[gy][gx], v)

    def is_empty(self):
        for row in self.grid:
            for v in row:
                if v > 0.01:
                    return False
        return True

    def get_input_vector(self):
        min_x = min_y = GRID
        max_x = max_y = -1
        for y in range(GRID):
            for x in range(GRID):
                if self.grid[y][x] > 0.1:
                    min_x = min(min_x, x); max_x = max(max_x, x)
                    min_y = min(min_y, y); max_y = max(max_y, y)
        if max_x < 0:
            return [v for row in self.grid for v in row]

        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0
        dx = int(round(GRID / 2.0 - cx))
        dy = int(round(GRID / 2.0 - cy))

        res = [0.0] * (GRID * GRID)
        for y in range(GRID):
            for x in range(GRID):
                nx, ny = x + dx, y + dy
                if 0 <= nx < GRID and 0 <= ny < GRID:
                    res[ny * GRID + nx] = self.grid[y][x]
        return res

    def _send(self, cmd, label=None):
        if self.proc.poll() is not None:
            print("[!] C++ уже мёртв")
            return
        vec = self.get_input_vector()
        payload = " ".join(f"{v:.3f}" for v in vec)
        line = f"{cmd} " + (f"{label} " if label is not None else "") + payload + "\n"
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except Exception as e:
            print(f"[!] Ошибка отправки: {e}")

    def send_predict(self):
        self._send("PREDICT")

    def clear(self):
        self.canvas.delete("all")
        self.grid = [[0.0] * GRID for _ in range(GRID)]
    def save_sample(self):
        if self.is_empty():
            print("[!] Сначала нарисуйте цифру")
            return

        path = os.path.join(HERE, "same_digit.txt")

        try:
            with open(path, "w", encoding="utf-8") as f:
                for row in self.grid:
                    f.write(" ".join(f"{v:.6f}" for v in row) + "\n")

            print("[+] Рисунок сохранён")

        except OSError as e:
            print(f"[!] Ошибка сохранения: {e}")


    def load_sample(self):
        path = os.path.join(HERE, "same_digit.txt")

        try:
            with open(path, "r", encoding="utf-8") as f:
                values = [
                    [float(v) for v in line.split()]
                    for line in f if line.strip()
                ]

            if len(values) != GRID or any(len(row) != GRID for row in values):
                raise ValueError("Неверный размер изображения")

            if any(not math.isfinite(v) or not 0 <= v <= 1
                for row in values for v in row):
                raise ValueError("Некорректные значения пикселей")

            self.grid = values
            self.canvas.delete("all")

            for y, row in enumerate(self.grid):
                for x, v in enumerate(row):
                    if v > 0.01:
                        shade = round(v * 255)
                        color = f"#{shade:02x}{shade:02x}{shade:02x}"
                        self.canvas.create_rectangle(
                            x * CELL, y * CELL,
                            (x + 1) * CELL, (y + 1) * CELL,
                            fill=color, outline=color
                        )

            self.drawing = False
            self.last_x = None
            self.last_y = None

            print("[+] Рисунок восстановлен")
            self.send_predict()

        except (OSError, ValueError) as e:
            print(f"[!] Ошибка загрузки: {e}")
    def close(self):
        try:
            self.proc.stdin.write("QUIT\n"); self.proc.stdin.flush()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()