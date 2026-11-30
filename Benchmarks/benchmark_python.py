import os
import time
import numpy as np
import pandas as pd

# Intentar importar PyTorch, TensorFlow y scikit-learn (opcionales según lo instalado)
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False

try:
    from sklearn.datasets import fetch_california_housing
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def generar_dataset(m: int, d: int, seed: int = 42):
    """Generador determinista (LCG) idéntico al de benchmark.js en fp32."""
    state = seed & 0xFFFFFFFF
    X = np.empty(m * d, dtype=np.float32)
    y = np.empty(m, dtype=np.float32)
    theta_real = np.array([((j % 5) + 1) * 0.25 for j in range(d)], dtype=np.float32)

    for i in range(m):
        suma = np.float32(0.0)
        base = i * d
        for j in range(d):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            u = state / 0xFFFFFFFF
            val = np.float32((u - 0.5) * 2.0)
            X[base + j] = val
            suma += val * theta_real[j]
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        u_noise = state / 0xFFFFFFFF
        ruido = np.float32((u_noise - 0.5) * 0.05)
        y[i] = suma + ruido

    return X.reshape(m, d), y


def calcular_mse_r2(y_true: np.ndarray, y_pred: np.ndarray):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    mse = float(ss_res / len(y_true))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return mse, r2


def bench_numpy_cpu(X: np.ndarray, y: np.ndarray, alpha: float, epochs: int):
    m, d = X.shape
    t0_up = time.perf_counter()
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    y_c = np.ascontiguousarray(y, dtype=np.float32).reshape(-1, 1)
    theta = np.zeros((d, 1), dtype=np.float32)
    scale = np.float32(alpha / m)
    upload_ms = (time.perf_counter() - t0_up) * 1000.0

    t0_tr = time.perf_counter()
    for _ in range(epochs):
        err = X_c @ theta - y_c
        grad = X_c.T @ err
        theta = theta - scale * grad
    train_ms = (time.perf_counter() - t0_tr) * 1000.0

    y_pred = (X_c @ theta).ravel()
    mse, r2 = calcular_mse_r2(y_c.ravel(), y_pred)
    return {
        "warmup_ms": 0.0,
        "upload_ms": upload_ms,
        "train_ms": train_ms,
        "ms_per_epoch": train_ms / epochs,
        "total_ms": upload_ms + train_ms,
        "mse": mse,
        "r2": r2,
    }


def bench_torch(X: np.ndarray, y: np.ndarray, alpha: float, epochs: int, device_str: str):
    device = torch.device(device_str)
    t0_warm = time.perf_counter()
    a = torch.zeros((2, 2), dtype=torch.float32, device=device)
    b = torch.zeros((2, 1), dtype=torch.float32, device=device)
    _ = a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t0_warm) * 1000.0

    t0_up = time.perf_counter()
    x_t = torch.from_numpy(X).to(device=device, dtype=torch.float32)
    y_t = torch.from_numpy(y).to(device=device, dtype=torch.float32).unsqueeze(1)
    theta = torch.zeros((X.shape[1], 1), dtype=torch.float32, device=device)
    scale = alpha / X.shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    upload_ms = (time.perf_counter() - t0_up) * 1000.0

    t0_tr = time.perf_counter()
    with torch.no_grad():
        for _ in range(epochs):
            err = x_t @ theta - y_t
            grad = x_t.T @ err
            theta -= scale * grad
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0_tr) * 1000.0

    pred = (x_t @ theta).squeeze(1).cpu().numpy()
    mse, r2 = calcular_mse_r2(y, pred)
    return {
        "warmup_ms": warmup_ms,
        "upload_ms": upload_ms,
        "train_ms": train_ms,
        "ms_per_epoch": train_ms / epochs,
        "total_ms": upload_ms + train_ms,
        "mse": mse,
        "r2": r2,
    }


def bench_tensorflow(X: np.ndarray, y: np.ndarray, alpha: float, epochs: int):
    t0_warm = time.perf_counter()
    a = tf.zeros((2, 2), dtype=tf.float32)
    b = tf.zeros((2, 1), dtype=tf.float32)
    _ = tf.linalg.matmul(a, b).numpy()
    warmup_ms = (time.perf_counter() - t0_warm) * 1000.0

    t0_up = time.perf_counter()
    x_tf = tf.constant(X, dtype=tf.float32)
    y_tf = tf.constant(y.reshape(-1, 1), dtype=tf.float32)
    theta = tf.Variable(tf.zeros((X.shape[1], 1), dtype=tf.float32))
    scale = tf.constant(alpha / X.shape[0], dtype=tf.float32)
    upload_ms = (time.perf_counter() - t0_up) * 1000.0

    @tf.function
    def step():
        err = tf.linalg.matmul(x_tf, theta) - y_tf
        grad = tf.linalg.matmul(x_tf, err, transpose_a=True)
        theta.assign_sub(scale * grad)

    # Warm-up de grafo tf.function
    step()
    t0_tr = time.perf_counter()
    for _ in range(epochs):
        step()
    _ = theta.numpy()
    train_ms = (time.perf_counter() - t0_tr) * 1000.0

    pred = tf.linalg.matmul(x_tf, theta).numpy().ravel()
    mse, r2 = calcular_mse_r2(y, pred)
    return {
        "warmup_ms": warmup_ms,
        "upload_ms": upload_ms,
        "train_ms": train_ms,
        "ms_per_epoch": train_ms / epochs,
        "total_ms": upload_ms + train_ms,
        "mse": mse,
        "r2": r2,
    }


def main():
    os.makedirs("Benchmarks/figuras", exist_ok=True)
    configuraciones = [
        (1000, 2),
        (1000, 50),
        (10000, 10),
        (10000, 100),
        (100000, 10),
        (100000, 100),
        (1000000, 10),
        (1000000, 50),
    ]
    epochs = 100
    alpha = 0.05
    filas_py = []

    print(f"Entornos disponibles -> PyTorch: {HAS_TORCH} | TensorFlow: {HAS_TF} | sklearn: {HAS_SKLEARN}")

    for n, d in configuraciones:
        print(f"Ejecutando Python baselines para N={n}, D={d}...")
        X, y = generar_dataset(n, d, seed=42)

        res_np = bench_numpy_cpu(X, y, alpha, epochs)
        filas_py.append({"impl": "NumPy_CPU", "N": n, "D": d, **res_np})

        if HAS_TORCH:
            res_th_cpu = bench_torch(X, y, alpha, epochs, "cpu")
            filas_py.append({"impl": "PyTorch_CPU", "N": n, "D": d, **res_th_cpu})
            if torch.cuda.is_available():
                res_th_gpu = bench_torch(X, y, alpha, epochs, "cuda")
                filas_py.append({"impl": "PyTorch_CUDA", "N": n, "D": d, **res_th_gpu})

        if HAS_TF:
            res_tf = bench_tensorflow(X, y, alpha, epochs)
            filas_py.append({"impl": "TF_Python", "N": n, "D": d, **res_tf})

    df_py = pd.DataFrame(filas_py)
    df_py.to_csv("Benchmarks/benchmark_python.csv", index=False)
    print("Guardado: Benchmarks/benchmark_python.csv")

    # Dataset real opcional (California Housing)
    if HAS_SKLEARN:
        try:
            data = fetch_california_housing()
            scaler = StandardScaler()
            X_real = scaler.fit_transform(data.data).astype(np.float32)
            y_real = ((data.target - np.mean(data.target)) / (np.std(data.target) + 1e-8)).astype(np.float32)
            res_real = bench_numpy_cpu(X_real, y_real, alpha=0.05, epochs=200)
            print(f"Dataset Real (California Housing N={X_real.shape[0]}, D={X_real.shape[1]}, 200 ep): "
                  f"Train={res_real['train_ms']:.2f} ms | MSE={res_real['mse']:.6f} | R2={res_real['r2']:.6f}")
        except Exception as e:
            print(f"No se pudo descargar California Housing ({e}).")

    # Combinar con benchmark_navegador.csv si existe
    nav_path = "Benchmarks/benchmark_navegador.csv"
    if os.path.exists(nav_path):
        df_nav = pd.read_csv(nav_path)
        df_all = pd.concat([df_nav, df_py], ignore_index=True)
        df_all.to_csv("Benchmarks/resultados_completos.csv", index=False)
        print("Guardado: Benchmarks/resultados_completos.csv")

        # Calcular speedup y punto de quiebre (break-even point) frente a NumPy_CPU y TFJS_WebGPU
        piv = df_all.pivot_table(index=["N", "D"], columns="impl", values="train_ms")
        print("\n=== Resumen Train Time (ms) y Speedup de WebGPU_WGSL ===")
        for (n, d), row in piv.iterrows():
            wg = row.get("WebGPU_WGSL", np.nan)
            np_t = row.get("NumPy_CPU", np.nan)
            tfjs_wg = row.get("TFJS_WebGPU", np.nan)
            sp_np = (np_t / wg) if (pd.notna(wg) and pd.notna(np_t) and wg > 0) else np.nan
            sp_tfjs = (tfjs_wg / wg) if (pd.notna(wg) and pd.notna(tfjs_wg) and wg > 0) else np.nan
            print(f"N={n:<7} D={d:<3} | WebGPU_WGSL={wg:8.2f} ms | NumPy_CPU={np_t:8.2f} ms (x{sp_np:5.2f}) | TFJS_WebGPU={tfjs_wg:8.2f} ms (x{sp_tfjs:5.2f})")

        if HAS_MPL:
            # Gráfica 1: Tiempo de entrenamiento vs N para D=10
            sub_d10 = df_all[df_all["D"] == 10]
            if not sub_d10.empty:
                plt.figure(figsize=(7, 4.5))
                for impl, grp in sub_d10.groupby("impl"):
                    grp_s = grp.sort_values("N")
                    plt.plot(grp_s["N"], grp_s["train_ms"], marker="o", label=impl)
                plt.xscale("log")
                plt.yscale("log")
                plt.xlabel("Número de instancias (N, escala log)")
                plt.ylabel("Tiempo de entrenamiento 100 épocas (ms, escala log)")
                plt.title("Escalabilidad con D = 10 características")
                plt.legend()
                plt.grid(True, which="both", linestyle="--", alpha=0.4)
                plt.tight_layout()
                plt.savefig("Benchmarks/figuras/escalabilidad_d10.png", dpi=300)
                plt.close()

            # Gráfica 2: Overhead de transferencia (Upload vs Train) en WebGPU_WGSL
            sub_wg = df_all[df_all["impl"] == "WebGPU_WGSL"].copy()
            if not sub_wg.empty:
                sub_wg["cfg"] = sub_wg["N"].astype(str) + "x" + sub_wg["D"].astype(str)
                plt.figure(figsize=(8, 4.5))
                x_idx = np.arange(len(sub_wg))
                plt.bar(x_idx, sub_wg["upload_ms"], label="Upload CPU->GPU (ms)")
                plt.bar(x_idx, sub_wg["train_ms"], bottom=sub_wg["upload_ms"], label="Train GPU (ms)")
                plt.xticks(x_idx, sub_wg["cfg"], rotation=30, ha="right")
                plt.ylabel("Tiempo (ms)")
                plt.title("Desglose Upload vs. Train en WebGPU Nativo (WGSL)")
                plt.legend()
                plt.grid(True, axis="y", linestyle="--", alpha=0.4)
                plt.tight_layout()
                plt.savefig("Benchmarks/figuras/desglose_webgpu.png", dpi=300)
                plt.close()

            print("Gráficas guardadas en Benchmarks/figuras/")
    else:
        print(f"Aviso: No se encontró {nav_path}. Coloca ahí el CSV descargado del navegador para consolidar y graficar.")


if __name__ == "__main__":
    main()