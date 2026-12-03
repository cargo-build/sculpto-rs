use std::collections::HashSet;

use bevy::asset::{embedded_asset, AssetEvent, RenderAssetUsages};
use bevy::camera::visibility::NoFrustumCulling;
use bevy::light::NotShadowCaster;
use bevy::mesh::morph::MeshMorphWeights;
use bevy::mesh::skinning::SkinnedMesh;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::wireframe::{Wireframe, WireframeConfig, WireframePlugin};
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

use super::{inspection::Inspection, SceneMeshFilter};

pub(super) fn install(app: &mut App) {
    embedded_asset!(app, "contour_vertex.wesl");
    app.add_plugins((
        WireframePlugin::default(),
        MaterialPlugin::<ContourMaterial>::default(),
    ))
    .insert_resource(WireframeConfig {
        default_color: Color::BLACK,
        ..default()
    })
    .add_systems(Startup, prepare_material);
}

type ContourMaterial = ExtendedMaterial<StandardMaterial, ContourDepth>;

#[derive(Asset, Reflect, AsBindGroup, Clone, Debug)]
struct ContourDepth {}

impl MaterialExtension for ContourDepth {
    fn vertex_shader() -> ShaderRef {
        "embedded://cloth_viewer/contour_vertex.wesl".into()
    }
}

#[derive(Resource)]
pub(super) struct LineMaterial(Handle<ContourMaterial>);

fn prepare_material(mut commands: Commands, mut materials: ResMut<Assets<ContourMaterial>>) {
    commands.insert_resource(LineMaterial(materials.add(ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::BLACK,
            unlit: true,
            alpha_mode: AlphaMode::Blend,
            ..default()
        },
        extension: ContourDepth {},
    })));
}

/// Excluded from asset counts, auto-fit and hover picking.
#[derive(Component)]
pub(super) struct ContourMesh;

#[derive(Component)]
pub(super) struct LineOverlay {
    entity: Entity,
    source: AssetId<Mesh>,
    lines: Handle<Mesh>,
}

#[derive(bevy::ecs::query::QueryData)]
pub(super) struct ContourTarget {
    entity: Entity,
    handle: &'static Mesh3d,
    native: Has<Wireframe>,
    line: Option<&'static LineOverlay>,
    skin: Option<Ref<'static, SkinnedMesh>>,
    morph: Option<Ref<'static, MeshMorphWeights>>,
}

pub(super) fn update(
    mut commands: Commands,
    inspection: Res<Inspection>,
    material: Option<Res<LineMaterial>>,
    mut assets: ResMut<Assets<Mesh>>,
    mut events: MessageReader<AssetEvent<Mesh>>,
    meshes: Query<ContourTarget, SceneMeshFilter>,
) {
    if !inspection.enabled && !inspection.is_changed() {
        events.clear();
        return;
    }
    let updated: HashSet<_> = events
        .read()
        .filter_map(|event| match event {
            AssetEvent::Modified { id } => Some(*id),
            _ => None,
        })
        .collect();
    for part in &meshes {
        let mesh = assets.get(part.handle);
        let visible =
            inspection.enabled && mesh.is_some_and(|mesh| mesh.primitive_topology().is_triangles());
        // Bevy 0.20.1's wireframe specialization omits the morph pipeline bit.
        // Standard PBR lines use the same deformation pipeline as the shaded surface.
        let native = visible
            && inspection.native_wireframe
            && part.morph.is_none()
            && mesh.is_none_or(|mesh| mesh.get_morph_targets().is_none());
        match (native, part.native) {
            (true, false) => {
                commands.entity(part.entity).insert(Wireframe);
            }
            (false, true) => {
                commands.entity(part.entity).remove::<Wireframe>();
            }
            _ => {}
        }
        let use_lines = visible && !native;
        let source = part.handle.id();
        if let Some(line) = part.line {
            if use_lines && line.source == source {
                if updated.contains(&source) {
                    if let Some(lines) = mesh.and_then(line_mesh) {
                        if let Some(mut slot) = assets.get_mut(&line.lines) {
                            *slot = lines;
                        }
                    }
                }
                sync_deformation(&mut commands.entity(line.entity), &part);
                continue;
            }
            commands.entity(line.entity).try_despawn();
            commands.entity(part.entity).remove::<LineOverlay>();
        }
        if use_lines {
            if let Some((lines, material)) = mesh.and_then(line_mesh).zip(material.as_deref()) {
                let lines = assets.add(lines);
                let mut overlay = commands.spawn((
                    ContourMesh,
                    ChildOf(part.entity),
                    Mesh3d(lines.clone()),
                    MeshMaterial3d(material.0.clone()),
                    NotShadowCaster,
                    NoFrustumCulling,
                ));
                if let Some(skin) = &part.skin {
                    overlay.insert((**skin).clone());
                }
                if let Some(morph) = &part.morph {
                    overlay.insert((**morph).clone());
                }
                let entity = overlay.id();
                commands.entity(part.entity).insert(LineOverlay {
                    entity,
                    source,
                    lines,
                });
            }
        }
    }
}

fn sync_deformation(overlay: &mut EntityCommands, part: &ContourTargetItem) {
    if let Some(skin) = &part.skin {
        if skin.is_changed() {
            overlay.insert((**skin).clone());
        }
    }
    if let Some(morph) = &part.morph {
        if morph.is_changed() {
            overlay.insert((**morph).clone());
        }
    }
}

fn line_mesh(mesh: &Mesh) -> Option<Mesh> {
    let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?;
    let vertex_count = positions.len();
    let mut visited = HashSet::new();
    let lines = triangles(mesh, vertex_count)
        .filter(|(_, vertices)| vertices.iter().all(|index| *index < vertex_count))
        .flat_map(|(_, [a, b, c])| [[a, b], [b, c], [c, a]])
        .filter(|&[a, b]| a != b && visited.insert((a.min(b), a.max(b))))
        .filter_map(|[a, b]| Some([u32::try_from(a).ok()?, u32::try_from(b).ok()?]))
        .flatten()
        .collect::<Vec<_>>();
    if lines.is_empty() {
        return None;
    }
    let mut wire = Mesh::new(PrimitiveTopology::LineList, RenderAssetUsages::default())
        .with_inserted_indices(Indices::U32(lines));
    for attr in [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_JOINT_INDEX,
        Mesh::ATTRIBUTE_JOINT_WEIGHT,
    ] {
        if let Some(values) = mesh.attribute(attr) {
            wire.insert_attribute(attr, values.clone());
        }
    }
    if let Some(targets) = mesh.get_morph_targets() {
        wire.set_morph_targets(targets.to_vec());
    }
    Some(wire)
}

pub(super) fn triangles(
    mesh: &Mesh,
    vertices: usize,
) -> impl Iterator<Item = (usize, [usize; 3])> + '_ {
    let indices = mesh.indices();
    let count = indices.map_or(vertices, Indices::len);
    let index = move |offset| match indices {
        Some(Indices::U16(values)) => usize::from(values[offset]),
        Some(Indices::U32(values)) => values[offset] as usize,
        None => offset,
    };
    let (triangle_count, stride) = match mesh.primitive_topology() {
        PrimitiveTopology::TriangleList => (count / 3, 3),
        PrimitiveTopology::TriangleStrip => (count.saturating_sub(2), 1),
        _ => (0, 0),
    };
    (0..triangle_count).map(move |triangle| {
        let offset = triangle * stride;
        let mut vertices = [index(offset), index(offset + 1), index(offset + 2)];
        if stride == 1 && triangle % 2 == 1 {
            vertices.swap(0, 1);
        }
        (triangle, vertices)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::morph::MorphAttributes;

    #[test]
    fn morph_targets_use_deforming_line_meshes_even_on_native_wireframe_adapters() {
        let mut app = App::new();
        let mut meshes = Assets::<Mesh>::default();
        let position = Mesh::ATTRIBUTE_POSITION;
        let original = meshes.add(
            Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            )
            .with_inserted_attribute(
                position,
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            )
            .with_morph_targets(vec![
                MorphAttributes::from([
                    Vec3::Z,
                    Vec3::ZERO,
                    Vec3::ZERO
                ]);
                3
            ]),
        );
        app.insert_resource(meshes)
            .insert_resource(LineMaterial(Handle::default()))
            .insert_resource(Inspection {
                available: true,
                native_wireframe: true,
                enabled: true,
                ..default()
            })
            .add_message::<AssetEvent<Mesh>>()
            .add_systems(Update, update);
        let parent = app
            .world_mut()
            .spawn((
                Mesh3d(original),
                MeshMorphWeights::Value { weights: vec![0.5] },
            ))
            .id();
        app.update();
        assert!(app.world().get::<Wireframe>(parent).is_none());
        let overlay = app.world().get::<LineOverlay>(parent).unwrap();
        let lines = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&overlay.lines)
            .unwrap();
        assert_eq!(lines.primitive_topology(), PrimitiveTopology::LineList);
        assert_eq!(lines.indices().unwrap().len(), 6);
        assert_eq!(lines.get_morph_targets().unwrap()[2].position, Vec3::Z);
        assert!(matches!(
            app.world().get::<MeshMorphWeights>(overlay.entity),
            Some(MeshMorphWeights::Value { weights }) if weights == &[0.5]
        ));
    }
}
