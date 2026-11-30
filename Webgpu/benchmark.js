import { WebGPULinearRegression } from "./linear_regression_gpu.js";

const logEl = document.getElementById("log");
const tbody = document.querySelector("#tablaResultados tbody");
const btnRun = document.getElementById("btnRun");
const btnCsv = document.getElementById("btnCsv");

let resultadosGlobales = [];

function log(msg) {
  logEl.innerHTML += `<br>${msg}`;
  logEl.scrollTop = logEl.scrollHeight;
  console.log(msg);
}

// Generador determinista idéntico al que usaremos en Python
function generarDataset(m, d, seed = 42) {
  let state = seed >>> 0;
  const rand = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0xffffffff;
  };

  const X = new Float32Array(m * d);
  const y = new Float32Array(m);
  const thetaReal = new Float32Array(d);

  for (let j = 0; j < d; j++) {
    thetaReal[j] = ((j % 5) + 1) * 0.25;
  }

  for (let i = 0; i < m; i++) {
    let suma = 0;
    for (let j = 0; j < d; j++) {
      // Valores en [-1, 1] para estabilidad numérica uniforme en todas las dimensiones D
      const val = (rand() - 0.5) * 2.0;
      X[i * d + j] = val;
      suma += val * thetaReal[j];
    }
    const ruido = (rand() - 0.5) * 0.05;
    y[i] = suma + ruido;
  }

  return { X, y };
}

function agregarFilaTabla(r) {
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${r.impl}</td>
    <td>${r.N}</td>
    <td>${r.D}</td>
    <td>${r.warmup_ms.toFixed(2)}</td>
    <td>${r.upload_ms.toFixed(2)}</td>
    <td>${r.train_ms.toFixed(2)}</td>
    <td>${r.ms_per_epoch.toFixed(4)}</td>
    <td>${r.total_ms.toFixed(2)}</td>
    <td>${r.mse.toFixed(6)}</td>
    <td>${r.r2.toFixed(6)}</td>
  `;
  tbody.appendChild(tr);
}

async function correrTFJS(backendName, { X, y, m, d, alpha, epochs }) {
  const t0Warmup = performance.now();
  await tf.setBackend(backendName);
  await tf.ready();
  // Ejecutar 1 paso dummy para compilar kernels (warm-up real)
  tf.tidy(() => {
    const a = tf.zeros([2, 2], "float32");
    const b = tf.zeros([2, 1], "float32");
    tf.matMul(a, b).dataSync();
  });
  const warmupMs = performance.now() - t0Warmup;

  // Subida CPU -> Tensor en backend
  const t0Upload = performance.now();
  const xTensor = tf.tensor2d(X, [m, d], "float32");
  const yTensor = tf.tensor2d(y, [m, 1], "float32");
  let theta = tf.zeros([d, 1], "float32");
  const lrOverM = tf.scalar(alpha / m, "float32");
  const uploadMs = performance.now() - t0Upload;

  // Entrenamiento vectorizado exacto: theta = theta - (alpha/m) * X^T * (X*theta - y)
  const t0Train = performance.now();
  for (let ep = 0; ep < epochs; ep++) {
    const nextTheta = tf.tidy(() => {
      const pred = tf.matMul(xTensor, theta);
      const err = tf.sub(pred, yTensor);
      const grad = tf.matMul(xTensor, err, true, false); // X^T * err
      return tf.sub(theta, tf.mul(lrOverM, grad));
    });
    theta.dispose();
    theta = nextTheta;
  }
  // Sincronizar ejecución GPU antes de detener el cronómetro
  await theta.data();
  const trainMs = performance.now() - t0Train;

  // Calcular MSE y R2
  const { mse, r2 } = tf.tidy(() => {
    const pred = tf.matMul(xTensor, theta);
    const err = tf.sub(pred, yTensor);
    const ssRes = tf.sum(tf.square(err)).dataSync()[0];
    const meanY = tf.mean(yTensor);
    const ssTot = tf.sum(tf.square(tf.sub(yTensor, meanY))).dataSync()[0];
    return {
      mse: ssRes / m,
      r2: ssTot > 0 ? 1 - ssRes / ssTot : 0,
    };
  });

  xTensor.dispose();
  yTensor.dispose();
  theta.dispose();
  lrOverM.dispose();

  return {
    warmup_ms: warmupMs,
    upload_ms: uploadMs,
    train_ms: trainMs,
    ms_per_epoch: trainMs / epochs,
    total_ms: uploadMs + trainMs,
    mse,
    r2,
  };
}

btnRun.addEventListener("click", async () => {
  btnRun.disabled = true;
  btnCsv.disabled = true;
  tbody.innerHTML = "";
  resultadosGlobales = [];

  const configuraciones = [
    { N: 1000, D: 2 },
    { N: 1000, D: 50 },
    { N: 10000, D: 10 },
    { N: 10000, D: 100 },
    { N: 100000, D: 10 },
    { N: 100000, D: 100 },
    { N: 1000000, D: 10 },
    { N: 1000000, D: 50 },
  ];

  const epochs = 100;
  const alpha = 0.05;

  log("Inicializando WebGPU Nativo...");
  const t0InitWebGPU = performance.now();
  const modeloNativo = await WebGPULinearRegression.create({ workgroupSize: 256 });
  const warmupNativoMs = performance.now() - t0InitWebGPU;

  for (const cfg of configuraciones) {
    log(`--- Probando N=${cfg.N}, D=${cfg.D} ---`);
    const { X, y } = generarDataset(cfg.N, cfg.D, 42);

    // 1. WebGPU Nativo (WGSL)
    try {
      const resNativo = await modeloNativo.fit({
        X, y, m: cfg.N, d: cfg.D, alpha, epochs,
      });
      const fila = {
        impl: "WebGPU_WGSL",
        N: cfg.N,
        D: cfg.D,
        warmup_ms: warmupNativoMs,
        upload_ms: resNativo.timings.uploadMs,
        train_ms: resNativo.timings.trainMs,
        ms_per_epoch: resNativo.timings.msPerEpoch,
        total_ms: resNativo.timings.totalAfterWarmupMs,
        mse: resNativo.mse,
        r2: resNativo.r2,
      };
      resultadosGlobales.push(fila);
      agregarFilaTabla(fila);
    } catch (e) {
      log(`Error WebGPU_WGSL (${cfg.N}x${cfg.D}): ${e.message}`);
    }

    // 2. TensorFlow.js (backend WebGPU)
    try {
      const resTfWebGPU = await correrTFJS("webgpu", {
        X, y, m: cfg.N, d: cfg.D, alpha, epochs,
      });
      const fila = {
        impl: "TFJS_WebGPU",
        N: cfg.N,
        D: cfg.D,
        ...resTfWebGPU,
      };
      resultadosGlobales.push(fila);
      agregarFilaTabla(fila);
    } catch (e) {
      log(`Error TFJS_WebGPU (${cfg.N}x${cfg.D}): ${e.message}`);
    }

    // 3. TensorFlow.js (backend WebGL)
    try {
      const resTfWebGL = await correrTFJS("webgl", {
        X, y, m: cfg.N, d: cfg.D, alpha, epochs,
      });
      const fila = {
        impl: "TFJS_WebGL",
        N: cfg.N,
        D: cfg.D,
        ...resTfWebGL,
      };
      resultadosGlobales.push(fila);
      agregarFilaTabla(fila);
    } catch (e) {
      log(`Error TFJS_WebGL (${cfg.N}x${cfg.D}): ${e.message}`);
    }
  }

  log("¡Suite de benchmark en navegador completada!");
  btnRun.disabled = false;
  btnCsv.disabled = false;
});

btnCsv.addEventListener("click", () => {
  const headers = ["impl", "N", "D", "warmup_ms", "upload_ms", "train_ms", "ms_per_epoch", "total_ms", "mse", "r2"];
  const lineas = [headers.join(",")];
  for (const r of resultadosGlobales) {
    lineas.push(headers.map((h) => r[h]).join(","));
  }
  const blob = new Blob([lineas.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "benchmark_navegador.csv";
  a.click();
  URL.revokeObjectURL(url);
});