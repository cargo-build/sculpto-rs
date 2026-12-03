import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, decompress_vertex},
    mesh_bindings::mesh,
    mesh_functions,
    mesh_view_bindings::view,
    morph::{layer_count, morph_position, weight_at},
    skinning,
    view_transformations::position_world_to_clip,
};

@vertex
fn vertex(input: Vertex) -> VertexOutput {
    let instance = input.instance_index;
    let vertex = decompress_vertex(input, instance);
    var position = vertex.position;
    @if(MORPH_TARGETS) {
        let vertex_index = vertex.index - mesh[instance].first_vertex_index;
        let descriptor = mesh[instance].morph_descriptor_index;
        for (var layer = 0u; layer < layer_count(descriptor); layer += 1u) {
            let weight = weight_at(layer, descriptor);
            if weight != 0.0 {
                position += morph_position(vertex_index, layer, descriptor) * weight;
            }
        }
    }

    @if(SKINNED)
    let world_from_local = skinning::skin_model(vertex.joint_indices, vertex.joint_weights, instance);
    @else
    let world_from_local = mesh_functions::get_world_from_local(instance);
    let world = mesh_functions::mesh_position_local_to_world(world_from_local, vec4f(position, 1.0));

    var out: VertexOutput;
    out.world_position = world;
    out.world_normal = vec3f(0.0, 0.0, 1.0);
    // Line primitives cannot use depth bias. Lift toward the eye along the same screen ray.
    out.position = position_world_to_clip(mix(world.xyz, view.world_position, 0.00015));
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = instance;
    return out;
}
