struct Params {
    m: u32,
    d: u32,
    alpha: f32,
    num_workgroups_m: u32
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> error: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial_grad: array<f32>;

var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    let tid = local_id.x;
    let wg_fila = wg_id.x;
    let col = wg_id.y;

    if (col >= params.d || wg_fila >= params.num_workgroups_m) {
        return;
    }

    let fila = wg_fila * 256u + tid;
    var val: f32 = 0.0;
    if (fila < params.m) {
        val = X[fila * params.d + col] * error[fila];
    }
    shared_sum[tid] = val;

    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        partial_grad[col * params.num_workgroups_m + wg_fila] = shared_sum[0];
    }
}