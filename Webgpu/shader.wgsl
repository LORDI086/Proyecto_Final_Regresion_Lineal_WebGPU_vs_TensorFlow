@group(0) @binding(0) var<storage, read_write> datos: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if (idx < arrayLength(&datos)) {
        datos[idx] = datos[idx] * 2.0;
    }
}