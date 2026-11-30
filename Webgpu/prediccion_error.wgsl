struct Params {
    m: u32,
    d: u32,
    alpha: f32,
    num_workgroups_m: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> theta: array<f32>;
@group(0) @binding(3) var<storage, read> y: array<f32>;
@group(0) @binding(4) var<storage, read_write> error: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let fila = id.x;
    if (fila >= params.m) {
        return;
    }

    var pred: f32 = 0.0;
    for (var col: u32 = 0u; col < params.d; col = col + 1u) {
        let indice_x = fila * params.d + col;
        pred = pred + X[indice_x] * theta[col];
    }

    error[fila] = pred - y[fila];
}