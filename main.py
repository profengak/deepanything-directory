#!/usr/bin/env python3
"""
Depth Anything 3 — Procesador por lotes
========================================
Selecciona una carpeta raíz, procesa TODAS las imágenes con Depth Anything 3
y guarda los mapas de profundidad en una nueva carpeta manteniendo
exactamente la misma estructura de subdirectorios.

Nombre de salida: dpa_<nombre_original>.png

Instalación (solo la primera vez):
------------------------------------
    pip install torch torchvision
    pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git

    # Con GPU NVIDIA (recomendado):
    pip install xformers

Uso:
----
    python depth_anything_batch.py
"""

import os
import sys
import threading
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Verificar dependencias antes de importar
# ---------------------------------------------------------------------------

def check_and_install(package, import_name=None):
    import importlib
    name = import_name or package
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False

missing = []
if not check_and_install("torch"):
    missing.append("torch torchvision")
if not check_and_install("PIL", "PIL"):
    missing.append("Pillow")
if not check_and_install("numpy"):
    missing.append("numpy")

if missing:
    print("Faltan dependencias. Ejecuta:")
    for m in missing:
        print(f"  pip install {m}")
    sys.exit(1)

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, scrolledtext, messagebox
except ImportError:
    print("Error: tkinter no encontrado. En Linux: sudo apt install python3-tk")
    sys.exit(1)

import torch
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff", ".tif"}
OUTPUT_SUFFIX = "dpa_"
OUTPUT_FOLDER = "depth_anything_output"

MODELS = {
    "DA3-BASE (más rápido, ~400MB)":  "depth-anything/DA3-BASE",
    "DA3-LARGE (más preciso, ~1.2GB)": "depth-anything/DA3-LARGE",
}

COLORMAPS = {
    "Inferno (default)": "inferno",
    "Magma":             "magma",
    "Plasma":            "plasma",
    "Viridis":           "viridis",
    "Grises":            "gray",
}

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def collect_images(root: Path) -> list[Path]:
    """Recolecta recursivamente todas las imágenes, ignorando la carpeta de salida."""
    images = []
    for p in sorted(root.rglob("*")):
        if OUTPUT_FOLDER in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            if p.stem.startswith("depthvis_"):
                continue
            images.append(p)
    return images


def depth_to_colormap(depth_array: np.ndarray, colormap: str) -> Image.Image:
    """Convierte un array de profundidad (float) a imagen PNG con colormap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt

    # Normalizar 0–1
    d_min, d_max = depth_array.min(), depth_array.max()
    if d_max - d_min > 1e-8:
        normalized = (depth_array - d_min) / (d_max - d_min)
    else:
        normalized = np.zeros_like(depth_array)

    cmap = plt.get_cmap(colormap)
    colored = cmap(normalized)                     # RGBA float
    colored_uint8 = (colored[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(colored_uint8)


def build_output_path(root: Path, img_path: Path, output_root: Path) -> Path:
    """Replica la estructura de directorios en output_root."""
    rel = img_path.relative_to(root)
    out_name = OUTPUT_SUFFIX + img_path.stem + ".png"
    return output_root / rel.parent / out_name


# ---------------------------------------------------------------------------
# Carga del modelo (una sola vez)
# ---------------------------------------------------------------------------

_model_cache = {}

def load_model(model_id: str, device: torch.device):
    if model_id not in _model_cache:
        from depth_anything_3.api import DepthAnything3
        model = DepthAnything3.from_pretrained(model_id)
        model = model.to(device=device)
        model.eval()
        _model_cache[model_id] = model
    return _model_cache[model_id]


def process_single_image(
    model,
    img_path: Path,
    root: Path,
    output_root: Path,
    colormap: str,
    save_raw_npz: bool,
) -> tuple[bool, str]:
    """Procesa una imagen y guarda el mapa de profundidad."""
    try:
        prediction = model.inference([str(img_path)])

        # depth: [N, H, W] float32 — puede ser numpy array o tensor PyTorch
        depth_raw = prediction.depth[0]
        if hasattr(depth_raw, "cpu"):
            depth_np = depth_raw.cpu().numpy()
        else:
            depth_np = np.asarray(depth_raw)

        out_path = build_output_path(root, img_path, output_root)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Guardar imagen colorizada
        depth_img = depth_to_colormap(depth_np, colormap)
        depth_img.save(str(out_path))

        # Guardar array crudo opcional
        if save_raw_npz:
            npz_path = out_path.with_suffix(".npz")
            np.savez_compressed(str(npz_path), depth=depth_np)

        rel = img_path.relative_to(root)
        return True, f"✓  {rel}  →  {out_path.name}"

    except Exception as e:
        rel = img_path.relative_to(root)
        return False, f"✗  {rel}  —  {e}"


# ---------------------------------------------------------------------------
# Interfaz gráfica
# ---------------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Depth Anything 3 — Procesador por lotes")
        self.geometry("860x700")
        self.resizable(True, True)

        self.root_path: Path | None = None
        self.images: list[Path] = []
        self.running = False
        self._stop_flag = False

        self._build_ui()
        self._check_da3_installed()

    # ------------------------------------------------------------------
    # Verificación de instalación
    # ------------------------------------------------------------------

    def _check_da3_installed(self):
        try:
            from depth_anything_3.api import DepthAnything3  # noqa: F401
            self._log("Depth Anything 3 detectado y listo.", "ok")
        except ImportError:
            self._log("⚠  Depth Anything 3 NO está instalado.", "warn")
            self._log("   Ejecuta en tu terminal:", "warn")
            self._log("   pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git", "warn")
            self._log("   pip install matplotlib", "warn")

    # ------------------------------------------------------------------
    # Construcción de la UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        PAD = 12
        BG    = "#F7F7F5"
        CARD  = "#FFFFFF"
        FG    = "#1A1A1A"
        FG2   = "#666660"
        BLUE  = "#185FA5"

        self.configure(bg=BG)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame",       background=BG)
        style.configure("Card.TFrame",  background=CARD)
        style.configure("TLabel",       background=BG, foreground=FG, font=("Helvetica", 11))
        style.configure("Muted.TLabel", background=CARD, foreground=FG2, font=("Helvetica", 10))
        style.configure("H1.TLabel",    background=BG, foreground=FG,  font=("Helvetica", 14, "bold"))
        style.configure("TButton",      font=("Helvetica", 11), padding=6)
        style.configure("Go.TButton",   background=BLUE, foreground="white",
                        font=("Helvetica", 11, "bold"), padding=8)
        style.map("Go.TButton",
                  background=[("active", "#0C447C"), ("disabled", "#AAAAAA")])
        style.configure("Horizontal.TProgressbar",
                        troughcolor="#E4E4E0", background=BLUE, thickness=8)

        wrap = ttk.Frame(self, padding=PAD)
        wrap.pack(fill="both", expand=True)

        # ── Título ──────────────────────────────────────────────────────
        ttk.Label(wrap, text="Depth Anything 3 — Procesador por lotes", style="H1.TLabel").pack(anchor="w", pady=(0, 2))
        ttk.Label(wrap, text="Genera mapas de profundidad para todas las imágenes de una carpeta, conservando la estructura de directorios.",
                  foreground=FG2, background=BG, wraplength=800).pack(anchor="w", pady=(0, PAD))

        # ── 1. Carpeta raíz ─────────────────────────────────────────────
        c1 = self._card(wrap, "1 · Carpeta raíz")
        r1 = ttk.Frame(c1, style="Card.TFrame")
        r1.pack(fill="x")
        self.folder_var = tk.StringVar(value="Ninguna carpeta seleccionada")
        ttk.Label(r1, textvariable=self.folder_var, style="Muted.TLabel",
                  wraplength=580, justify="left").pack(side="left", fill="x", expand=True)
        ttk.Button(r1, text="📂  Seleccionar carpeta", command=self._select_folder).pack(side="right")

        # ── 2. Opciones ─────────────────────────────────────────────────
        c2 = self._card(wrap, "2 · Opciones")
        opts = ttk.Frame(c2, style="Card.TFrame")
        opts.pack(fill="x")

        # Modelo
        ttk.Label(opts, text="Modelo:", style="Muted.TLabel").grid(row=0, column=0, sticky="w", padx=(0,6))
        self.model_var = tk.StringVar(value=list(MODELS.keys())[0])
        ttk.Combobox(opts, textvariable=self.model_var,
                     values=list(MODELS.keys()), width=32, state="readonly").grid(row=0, column=1, padx=(0,20))

        # Colormap
        ttk.Label(opts, text="Colormap:", style="Muted.TLabel").grid(row=0, column=2, sticky="w", padx=(0,6))
        self.cmap_var = tk.StringVar(value=list(COLORMAPS.keys())[0])
        ttk.Combobox(opts, textvariable=self.cmap_var,
                     values=list(COLORMAPS.keys()), width=18, state="readonly").grid(row=0, column=3, padx=(0,20))

        # NPZ
        self.npz_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="Guardar también array crudo (.npz)",
                        variable=self.npz_var, style="TCheckbutton").grid(row=0, column=4, sticky="w")

        # GPU info
        device_name = "CUDA (GPU)" if torch.cuda.is_available() else "CPU (sin GPU detectada)"
        ttk.Label(c2, text=f"Dispositivo: {device_name}", style="Muted.TLabel").pack(anchor="w", pady=(8, 0))

        # ── 3. Carpeta de salida ────────────────────────────────────────
        c3 = self._card(wrap, "3 · Carpeta de salida")
        r3 = ttk.Frame(c3, style="Card.TFrame")
        r3.pack(fill="x")
        ttk.Label(r3, text="Nombre de la carpeta de salida:", style="Muted.TLabel").pack(side="left", padx=(0,8))
        self.out_folder_var = tk.StringVar(value=OUTPUT_FOLDER)
        ttk.Entry(r3, textvariable=self.out_folder_var, width=28).pack(side="left")
        ttk.Label(c3, text="Se creará dentro de la carpeta raíz. Cada archivo se llamará  dpa_<nombre_original>.png",
                  style="Muted.TLabel").pack(anchor="w", pady=(4,0))

        # ── Botones ──────────────────────────────────────────────────────
        ctrl = ttk.Frame(wrap)
        ctrl.pack(fill="x", pady=(PAD, 4))
        self.start_btn = ttk.Button(ctrl, text="▶  Iniciar procesamiento",
                                    style="Go.TButton", command=self._start)
        self.start_btn.pack(side="left")
        self.stop_btn  = ttk.Button(ctrl, text="⏹  Detener",
                                    command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.open_btn  = ttk.Button(ctrl, text="📁  Abrir carpeta de salida",
                                    command=self._open_output, state="disabled")
        self.open_btn.pack(side="right")

        # ── Status ───────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="Listo.")
        ttk.Label(wrap, textvariable=self.status_var, foreground=FG2, background=BG).pack(anchor="w")

        self.progress = ttk.Progressbar(wrap, style="Horizontal.TProgressbar", mode="determinate")
        self.progress.pack(fill="x", pady=(2, 6))

        # ── Stats ────────────────────────────────────────────────────────
        sf = ttk.Frame(wrap)
        sf.pack(fill="x", pady=(0, 6))
        self.stat_total = self._stat(sf, "Total",       "0", "#185FA5")
        self.stat_done  = self._stat(sf, "Completadas", "0", "#3B6D11")
        self.stat_error = self._stat(sf, "Errores",     "0", "#A32D2D")

        # ── Log ──────────────────────────────────────────────────────────
        self.log = scrolledtext.ScrolledText(
            wrap, height=10, font=("Courier", 10),
            bg="#1A1A1A", fg="#D4D4D4",
            insertbackground="white", relief="flat", bd=0, padx=10, pady=8,
        )
        self.log.pack(fill="both", expand=True)
        self.log.tag_config("ok",   foreground="#4EC9B0")
        self.log.tag_config("err",  foreground="#F48771")
        self.log.tag_config("info", foreground="#9CDCFE")
        self.log.tag_config("warn", foreground="#CE9178")

    def _card(self, parent, title: str) -> ttk.Frame:
        outer = ttk.Frame(parent, style="Card.TFrame", padding=12)
        outer.pack(fill="x", pady=(0, 8))
        outer.configure(relief="solid")
        tk.Label(outer, text=title, bg="#FFFFFF", fg="#555550",
                 font=("Helvetica", 10, "bold")).pack(anchor="w", pady=(0, 6))
        return outer

    def _stat(self, parent, label: str, value: str, color: str):
        f = tk.Frame(parent, bg="#F0F0EC", padx=14, pady=6)
        f.pack(side="left", padx=(0, 8))
        v = tk.Label(f, text=value, bg="#F0F0EC", fg=color, font=("Helvetica", 20, "bold"))
        v.pack()
        tk.Label(f, text=label, bg="#F0F0EC", fg="#888880", font=("Helvetica", 10)).pack()
        return v

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------

    def _select_folder(self):
        path = filedialog.askdirectory(title="Seleccionar carpeta raíz con imágenes")
        if not path:
            return
        self.root_path = Path(path)
        self.images = collect_images(self.root_path)
        n = len(self.images)
        self.folder_var.set(str(self.root_path))
        self.stat_total.config(text=str(n))
        self.stat_done.config(text="0")
        self.stat_error.config(text="0")
        self.progress["value"] = 0
        if n == 0:
            self._log("No se encontraron imágenes en la carpeta.", "warn")
            self.status_var.set("Sin imágenes. Elige otra carpeta.")
        else:
            self._log(f"Encontradas {n} imágenes en: {self.root_path}", "ok")
            self.status_var.set(f"{n} imágenes listas.")

    def _start(self):
        if not self.root_path:
            messagebox.showwarning("Carpeta requerida", "Selecciona una carpeta raíz primero.")
            return
        if not self.images:
            messagebox.showwarning("Sin imágenes", "No hay imágenes en la carpeta seleccionada.")
            return

        # Verificar DA3
        try:
            from depth_anything_3.api import DepthAnything3  # noqa: F401
        except ImportError:
            messagebox.showerror(
                "Depth Anything 3 no instalado",
                "Ejecuta en tu terminal:\n\n"
                "pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git\n"
                "pip install matplotlib"
            )
            return

        self.running = True
        self._stop_flag = False
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.open_btn.config(state="disabled")

        model_id  = MODELS[self.model_var.get()]
        colormap  = COLORMAPS[self.cmap_var.get()]
        save_npz  = self.npz_var.get()
        out_name  = self.out_folder_var.get().strip() or OUTPUT_FOLDER
        output_root = self.root_path / out_name

        thread = threading.Thread(
            target=self._run,
            args=(model_id, colormap, save_npz, output_root),
            daemon=True,
        )
        thread.start()

    def _stop(self):
        self._stop_flag = True
        self._log("Deteniendo después de la imagen actual...", "warn")
        self.stop_btn.config(state="disabled")

    def _open_output(self):
        out = self.root_path / (self.out_folder_var.get().strip() or OUTPUT_FOLDER)
        if not out.exists():
            return
        import subprocess, platform
        system = platform.system()
        if system == "Windows":
            os.startfile(out)
        elif system == "Darwin":
            subprocess.Popen(["open", str(out)])
        else:
            subprocess.Popen(["xdg-open", str(out)])

    # ------------------------------------------------------------------
    # Procesamiento en hilo
    # ------------------------------------------------------------------

    def _run(self, model_id: str, colormap: str, save_npz: bool, output_root: Path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._log(f"Dispositivo: {device}", "info")
        self._log(f"Cargando modelo {model_id}...", "info")
        self._log("(La primera vez descarga los pesos, puede tardar unos minutos)", "warn")

        try:
            model = load_model(model_id, device)
        except Exception as e:
            self._log(f"Error cargando modelo: {e}", "err")
            self.after(0, self._reset_buttons)
            return

        self._log(f"Modelo listo. Procesando {len(self.images)} imágenes...", "ok")
        self._log(f"Salida → {output_root}", "info")

        total  = len(self.images)
        done   = 0
        errors = 0

        for i, img_path in enumerate(self.images):
            if self._stop_flag:
                self._log("Detenido por el usuario.", "warn")
                break

            self.after(0, lambda i=i: self._upd_progress(i, total))

            success, msg = process_single_image(
                model, img_path, self.root_path, output_root, colormap, save_npz
            )

            if success:
                done += 1
                self._log(msg, "ok")
            else:
                errors += 1
                self._log(msg, "err")

            self.after(0, lambda d=done, e=errors: (
                self.stat_done.config(text=str(d)),
                self.stat_error.config(text=str(e)),
            ))

        self.after(0, self._finish, done, errors, total, output_root)

    def _upd_progress(self, current: int, total: int):
        pct = int(current / total * 100) if total else 0
        self.progress["value"] = pct
        self.status_var.set(f"Procesando {current + 1} de {total}...")

    def _finish(self, done, errors, total, output_root):
        self.progress["value"] = 100
        self.running = False
        self._reset_buttons()
        self.status_var.set(f"Completado — {done} ✓  {errors} ✗  de {total} imágenes.")
        self._log(f"━━ Fin: {done} exitosas · {errors} errores · {total} total", "info")
        self._log(f"Archivos en: {output_root}", "ok")
        self.open_btn.config(state="normal")

    def _reset_buttons(self):
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _log(self, msg: str, tag: str = "info"):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        self.after(0, lambda: (
            self.log.insert("end", line, tag),
            self.log.see("end"),
        ))

=(([[EV2]]+[[EV3]]+[[EV4]]+[[EV5]]+[[EV6]]+[[EV9]]+[[EV12]]+[[EV7]]*0,375)+([[P1]]*3,5)+([[P2]]*3,5))




=if([[EV8]]>0, ((([[EV2]]+[[EV3]]+[[EV4]]+[[EV5]]+[[EV6]]+[[EV9]]+[[EV12]]+[[EV7]]+[[EV8]]+[[EV8]])*0,3)+([[P1]]*3,5)+([[P2]]*3,5)), ((([[EV2]]+[[EV3]]+[[EV4]]+[[EV5]]+[[EV6]]+[[EV9]]+[[EV12]]+[[EV7]])*0,375)+([[P1]]*3,5)+([[P2]]*3,5)))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = App()
    app.mainloop()
