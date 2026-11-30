struct Params {
    m: u32,
    d: u32,
    alpha: f32,
    num_workgroups_m: u32
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partial_grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> theta: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    if (col >= params.d) {
        return;
    }

    var grad_sum: f32 = 0.0;
    let base = col * params.num_workgroups_m;
    for (var w: u32 = 0u; w < params.num_workgroups_m; w = w + 1u) {
        grad_sum = grad_sum + partial_grad[base + w];
    }

    let gradiente = grad_sum / f32(params.m);
    theta[col] = theta[col] - params.alpha * gradiente;
}