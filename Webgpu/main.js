import { WebGPULinearRegression } from "./linear_regression_gpu.js";

const estadoEl = document.getElementById("estado");

function generarDatosSinteticos(m, d, seed = 42) {
  // Generador pseudoaleatorio determinista (LCG) para reproducibilidad
  let state = seed >>> 0;
  const rand = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0xffffffff;
  };

  const X = new Float32Array(m * d);
  const y = new Float32Array(m);
  const thetaReal = new Float32Array(d);

  for (let j = 0; j < d; j++) {
    thetaReal[j] = (j + 1) * 0.5;
  }

  for (let i = 0; i < m; i++) {
    let suma = 0;
    for (let j = 0; j < d; j++) {
      const val = (rand() - 0.5) * 4.0;
      X[i * d + j] = val;
      suma += val * thetaReal[j];
    }
    const ruido = (rand() - 0.5) * 0.1;
    y[i] = suma + ruido;
  }

  return { X, y, thetaReal };
}

async function run() {
  const t0Warmup = performance.now();
  const modelo = await WebGPULinearRegression.create({ workgroupSize: 256 });
  const warmupMs = performance.now() - t0Warmup;

  // Prueba con 10,000 filas y 10 características para probar workgroup_size(256)
  const m = 10000;
  const d = 10;
  const epochs = 150;
  const alpha = 0.05;
  const { X, y } = generarDatosSinteticos(m, d);

  const res = await modelo.fit({ X, y, m, d, alpha, epochs });

  estadoEl.innerHTML = `
    <strong>Módulo WebGPULinearRegression (workgroup_size = 256)</strong><br>
    Dataset: N = ${m}, D = ${d} | Épocas = ${epochs} | α = ${alpha}<br><br>
    <strong>Precisión (fp32):</strong> MSE = ${res.mse.toFixed(6)} | R² = ${res.r2.toFixed(6)}<br>
    <strong>Tiempos:</strong><br>
    • Warm-up / Compilación shaders: ${warmupMs.toFixed(2)} ms<br>
    • Subida CPU → GPU: ${res.timings.uploadMs.toFixed(2)} ms<br>
    • Entrenamiento GPU: ${res.timings.trainMs.toFixed(2)} ms (${res.timings.msPerEpoch.toFixed(4)} ms/época)<br>
    • Descarga GPU → CPU: ${res.timings.downloadMs.toFixed(2)} ms
  `;

  console.log("Resultado completo:", res);
}

run().catch((err) => {
  estadoEl.textContent = "Error al ejecutar el módulo WebGPU. Revisa la consola.";
  console.error(err);
});