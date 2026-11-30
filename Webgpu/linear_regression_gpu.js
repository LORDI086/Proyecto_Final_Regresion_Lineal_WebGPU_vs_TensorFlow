export class WebGPULinearRegression {
  constructor(device, { workgroupSize = 256 } = {}) {
    this.device = device;
    this.workgroupSize = workgroupSize;
    this.pipelines = null;
  }

  static async create({ workgroupSize = 256 } = {}) {
    if (!navigator.gpu) {
      throw new Error("WebGPU no está disponible en este navegador.");
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error("No se pudo obtener un adaptador de GPU.");
    }

    const requiredLimits = {};
    if (adapter.limits?.maxStorageBufferBindingSize) {
      requiredLimits.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
    }
    if (adapter.limits?.maxBufferSize) {
      requiredLimits.maxBufferSize = adapter.limits.maxBufferSize;
    }

    const device = await adapter.requestDevice({ requiredLimits });
    const model = new WebGPULinearRegression(device, { workgroupSize });
    await model.initPipelines();
    return model;
  }

  async #cargarModulo(ruta) {
    const res = await fetch(ruta);
    if (!res.ok) {
      throw new Error(`Error cargando shader ${ruta}: HTTP ${res.status}`);
    }
    const code = await res.text();
    return this.device.createShaderModule({ code });
  }

  async initPipelines() {
    if (this.pipelines) return;
    const [modPredError, modGradRed, modActTheta] = await Promise.all([
      this.#cargarModulo("./prediccion_error.wgsl"),
      this.#cargarModulo("./gradiente_reduccion.wgsl"),
      this.#cargarModulo("./actualizar_theta.wgsl"),
    ]);

    this.pipelines = {
      predError: this.device.createComputePipeline({
        layout: "auto",
        compute: { module: modPredError, entryPoint: "main" },
      }),
      gradRed: this.device.createComputePipeline({
        layout: "auto",
        compute: { module: modGradRed, entryPoint: "main" },
      }),
      actTheta: this.device.createComputePipeline({
        layout: "auto",
        compute: { module: modActTheta, entryPoint: "main" },
      }),
    };
  }

  #calcularMetricas(X, y, theta, errorFinal, m, d) {
    let ssRes = 0;
    let meanY = 0;
    for (let i = 0; i < m; i++) {
      meanY += y[i];
      ssRes += errorFinal[i] * errorFinal[i];
    }
    meanY /= m;

    let ssTot = 0;
    for (let i = 0; i < m; i++) {
      const diff = y[i] - meanY;
      ssTot += diff * diff;
    }

    const mse = ssRes / m;
    const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;

    return { mse, r2 };
  }

  async fit({ X, y, m, d, alpha = 0.01, epochs = 100, initialTheta = null }) {
    await this.initPipelines();

    const thetaInit = initialTheta
      ? new Float32Array(initialTheta)
      : new Float32Array(d).fill(0);

    const numWorkgroupsM = Math.ceil(m / this.workgroupSize);
    const numWorkgroupsD = Math.ceil(d / this.workgroupSize);

    // Uniform buffer (16 bytes): m (u32), d (u32), alpha (f32), num_workgroups_m (u32)
    const uniformData = new ArrayBuffer(16);
    new Uint32Array(uniformData, 0, 2).set([m, d]);
    new Float32Array(uniformData, 8, 1).set([alpha]);
    new Uint32Array(uniformData, 12, 1).set([numWorkgroupsM]);

    // 1. Subida de datos CPU -> GPU
    const t0Upload = performance.now();
    const uniformBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(uniformBuffer, 0, uniformData);

    const xBuffer = this.device.createBuffer({
      size: X.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(xBuffer, 0, X);

    const yBuffer = this.device.queue.writeBuffer
      ? (() => {
          const buf = this.device.createBuffer({
            size: y.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          this.device.queue.writeBuffer(buf, 0, y);
          return buf;
        })()
      : null;

    const thetaBuffer = this.device.createBuffer({
      size: thetaInit.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.device.queue.writeBuffer(thetaBuffer, 0, thetaInit);
    await this.device.queue.onSubmittedWorkDone();
    const uploadMs = performance.now() - t0Upload;

    // Buffers en VRAM
    const errorBuffer = this.device.createBuffer({
      size: m * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    const partialGradBuffer = this.device.createBuffer({
      size: Math.max(1, d * numWorkgroupsM) * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE,
    });

    const bgPredError = this.device.createBindGroup({
      layout: this.pipelines.predError.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: xBuffer } },
        { binding: 2, resource: { buffer: thetaBuffer } },
        { binding: 3, resource: { buffer: yBuffer } },
        { binding: 4, resource: { buffer: errorBuffer } },
      ],
    });

    const bgGradRed = this.device.createBindGroup({
      layout: this.pipelines.gradRed.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: xBuffer } },
        { binding: 2, resource: { buffer: errorBuffer } },
        { binding: 3, resource: { buffer: partialGradBuffer } },
      ],
    });

    const bgActTheta = this.device.createBindGroup({
      layout: this.pipelines.actTheta.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: partialGradBuffer } },
        { binding: 2, resource: { buffer: thetaBuffer } },
      ],
    });

    // 2. Entrenamiento en GPU
    const t0Train = performance.now();
    const encoder = this.device.createCommandEncoder();

    for (let ep = 0; ep < epochs; ep++) {
      const p1 = encoder.beginComputePass();
      p1.setPipeline(this.pipelines.predError);
      p1.setBindGroup(0, bgPredError);
      p1.dispatchWorkgroups(numWorkgroupsM);
      p1.end();

      const p2 = encoder.beginComputePass();
      p2.setPipeline(this.pipelines.gradRed);
      p2.setBindGroup(0, bgGradRed);
      p2.dispatchWorkgroups(numWorkgroupsM, d);
      p2.end();

      const p3 = encoder.beginComputePass();
      p3.setPipeline(this.pipelines.actTheta);
      p3.setBindGroup(0, bgActTheta);
      p3.dispatchWorkgroups(numWorkgroupsD);
      p3.end();
    }

    const readThetaBuffer = this.device.createBuffer({
      size: thetaInit.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const readErrorBuffer = this.device.createBuffer({
      size: m * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    encoder.copyBufferToBuffer(thetaBuffer, 0, readThetaBuffer, 0, thetaInit.byteLength);
    encoder.copyBufferToBuffer(errorBuffer, 0, readErrorBuffer, 0, m * Float32Array.BYTES_PER_ELEMENT);

    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    const trainMs = performance.now() - t0Train;

    // 3. Descarga GPU -> CPU
    const t0Download = performance.now();
    await Promise.all([
      readThetaBuffer.mapAsync(GPUMapMode.READ),
      readErrorBuffer.mapAsync(GPUMapMode.READ),
    ]);

    const theta = new Float32Array(readThetaBuffer.getMappedRange().slice(0));
    const errorFinal = new Float32Array(readErrorBuffer.getMappedRange().slice(0));
    readThetaBuffer.unmap();
    readErrorBuffer.unmap();
    const downloadMs = performance.now() - t0Download;

    const { mse, r2 } = this.#calcularMetricas(X, y, theta, errorFinal, m, d);

    // Liberar buffers temporales
    uniformBuffer.destroy();
    xBuffer.destroy();
    yBuffer.destroy();
    thetaBuffer.destroy();
    errorBuffer.destroy();
    partialGradBuffer.destroy();
    readThetaBuffer.destroy();
    readErrorBuffer.destroy();

    return {
      theta,
      mse,
      r2,
      timings: {
        uploadMs,
        trainMs,
        msPerEpoch: trainMs / epochs,
        downloadMs,
        totalAfterWarmupMs: uploadMs + trainMs + downloadMs,
      },
    };
  }
}