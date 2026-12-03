use bevy::camera::primitives::Aabb;
use bevy::ecs::query::QueryData;
use bevy::gltf::GltfMeshName;
use bevy::mesh::morph::{MeshMorphWeights, MorphWeights};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;
use bevy::render::{renderer::RenderDevice, settings::WgpuFeatures};
use bevy::window::PrimaryWindow;
use rapier3d::parry::bounding_volume::Aabb as RayBounds;
use rapier3d::parry::query::{details::local_ray_intersection_with_triangle, Ray, RayCast};
use serde::Serialize;

use super::{SceneMeshFilter, ViewerConfig};

pub(super) struct InspectionPlugin;

impl Plugin for InspectionPlugin {
    fn build(&self, app: &mut App) {
        super::contours::install(app);
        app.init_resource::<Inspection>()
            .add_systems(Startup, detect_contours)
            .add_systems(
                Update,
                (toggle, super::contours::update)
                    .chain()
                    .after(super::control_service),
            )
            .add_systems(
                PostUpdate,
                (pick, update_hud)
                    .chain()
                    .after(bevy::transform::TransformSystems::Propagate)
                    .after(super::cloth::LiveClothSystems),
            );
        super::orientation::install(app);
    }
}

#[derive(Resource, Default)]
pub(super) struct Inspection {
    pub available: bool,
    pub native_wireframe: bool,
    pub enabled: bool,
    pub cursor: Option<Vec2>,
    pub hover: Option<TriangleHit>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct TriangleHit {
    mesh: String,
    triangle: usize,
    vertices: [usize; 3],
    world: [f32; 3],
    uv: Option<[f32; 2]>,
    #[serde(skip)]
    outline: Option<[Vec2; 3]>,
}

fn detect_contours(device: Option<Res<RenderDevice>>, mut inspection: ResMut<Inspection>) {
    let required = WgpuFeatures::POLYGON_MODE_LINE | WgpuFeatures::IMMEDIATES;
    inspection.available = device.is_some();
    inspection.native_wireframe = device.is_some_and(|device| device.features().contains(required));
}

fn toggle(
    config: Res<ViewerConfig>,
    keys: Res<ButtonInput<KeyCode>>,
    mut inspection: ResMut<Inspection>,
) {
    if config.interactive && inspection.available && keys.just_pressed(KeyCode::KeyT) {
        inspection.enabled = !inspection.enabled;
        inspection.cursor = None;
    }
}

#[derive(QueryData)]
struct PickMesh {
    handle: &'static Mesh3d,
    transform: &'static GlobalTransform,
    visible: &'static InheritedVisibility,
    bounds: Option<&'static Aabb>,
    name: Option<&'static Name>,
    mesh_name: Option<&'static GltfMeshName>,
    skin: Option<&'static SkinnedMesh>,
    morph: Option<&'static MeshMorphWeights>,
}

#[derive(bevy::ecs::system::SystemParam)]
struct Poses<'w, 's> {
    globals: Query<'w, 's, &'static GlobalTransform>,
    weights: Query<'w, 's, &'static MorphWeights>,
    inverse_binds: Res<'w, Assets<SkinnedMeshInverseBindposes>>,
}

fn pick(
    mut inspection: ResMut<Inspection>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    meshes: Query<PickMesh, SceneMeshFilter>,
    assets: Res<Assets<Mesh>>,
    poses: Poses,
    mut scratch: Local<Vec<[f32; 3]>>,
) {
    if !inspection.enabled {
        if inspection.hover.is_some() {
            inspection.hover = None;
        }
        return;
    }
    let cursor = inspection
        .cursor
        .or_else(|| windows.single().ok()?.cursor_position());
    inspection.hover =
        cursor
            .zip(cameras.single().ok())
            .and_then(|(cursor, (camera, camera_transform))| {
                if !camera.logical_viewport_rect()?.contains(cursor) {
                    return None;
                }
                let ray = camera.viewport_to_world(camera_transform, cursor).ok()?;
                let mut nearest = f32::INFINITY;
                meshes
                    .iter()
                    .filter(|mesh| mesh.visible.get())
                    .filter_map(|part| {
                        let mesh = assets.get(part.handle)?;
                        let (hit, uv) = pick_mesh(mesh, &part, &poses, ray, nearest, &mut scratch)?;
                        nearest = hit.distance;
                        let mesh_name = part
                            .name
                            .map(Name::as_str)
                            .or_else(|| part.mesh_name.map(|name| name.0.as_str()))
                            .unwrap_or("Mesh");
                        let outline = match hit
                            .points
                            .map(|point| camera.world_to_viewport(camera_transform, point).ok())
                        {
                            [Some(a), Some(b), Some(c)] => Some([a, b, c]),
                            _ => None,
                        };
                        Some(TriangleHit {
                            mesh: mesh_name.to_owned(),
                            triangle: hit.triangle,
                            vertices: hit.indices,
                            world: (ray.origin + *ray.direction * hit.distance).to_array(),
                            uv,
                            outline,
                        })
                    })
                    .last()
            });
}

fn pick_mesh(
    mesh: &Mesh,
    part: &PickMeshItem,
    poses: &Poses,
    world_ray: Ray3d,
    nearest: f32,
    scratch: &mut Vec<[f32; 3]>,
) -> Option<(Intersection, Option<[f32; 2]>)> {
    let original = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
    let (vertices, ray) = match (part.skin, part.morph) {
        (None, None) => {
            let inverse = part.transform.affine().inverse();
            let start = inverse.transform_point3(world_ray.origin);
            let direction = inverse.transform_vector3(*world_ray.direction);
            let ray = Ray::new(start.to_array().into(), direction.to_array().into());
            if let Some(bounds) = part.bounds {
                let min = bounds.center - bounds.half_extents;
                let max = bounds.center + bounds.half_extents;
                let bounds = RayBounds::new(min.to_array().into(), max.to_array().into());
                bounds.cast_local_ray(&ray, nearest, true)?;
            }
            (original, ray)
        }
        _ => {
            pose_vertices(mesh, part, poses, original, scratch)?;
            let ray = Ray::new(
                world_ray.origin.to_array().into(),
                world_ray.direction.to_array().into(),
            );
            (scratch.as_slice(), ray)
        }
    };
    let mut hit = intersect(mesh, vertices, &ray, nearest)?;
    if part.skin.is_none() && part.morph.is_none() {
        hit.points = hit
            .points
            .map(|point| part.transform.transform_point(point));
    }
    let uv = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(points)) => hit
            .indices
            .iter()
            .zip(hit.barycentric)
            .try_fold(Vec2::ZERO, |uv, (index, weight)| {
                Some(uv + Vec2::from_array(*points.get(*index)?) * weight)
            })
            .map(|uv| uv.to_array()),
        _ => None,
    };
    Some((hit, uv))
}

fn pose_vertices(
    mesh: &Mesh,
    part: &PickMeshItem,
    poses: &Poses,
    original: &[[f32; 3]],
    posed: &mut Vec<[f32; 3]>,
) -> Option<()> {
    if original.is_empty() {
        return None;
    }
    posed.clear();
    posed.extend_from_slice(original);
    let weights = match part.morph {
        Some(MeshMorphWeights::Reference(owner)) => poses.weights.get(*owner).ok()?.weights(),
        Some(MeshMorphWeights::Value { weights }) => weights.as_slice(),
        None => &[],
    };
    if let Some(targets) = mesh.get_morph_targets() {
        for (deltas, weight) in targets.chunks_exact(posed.len()).zip(weights) {
            if *weight != 0.0 {
                for (vertex, delta) in posed.iter_mut().zip(deltas) {
                    *vertex = (Vec3::from_array(*vertex) + delta.position * *weight).to_array();
                }
            }
        }
    }
    match part.skin {
        Some(skin) => {
            let binds = poses.inverse_binds.get(&skin.inverse_bindposes)?;
            let matrices: Vec<_> = skin
                .joints
                .iter()
                .zip(binds.iter())
                .map(|(joint, bind)| Some(poses.globals.get(*joint).ok()?.to_matrix() * bind))
                .collect::<Option<_>>()?;
            let VertexAttributeValues::Uint16x4(joints) =
                mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)?
            else {
                return None;
            };
            let VertexAttributeValues::Float32x4(weights) =
                mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)?
            else {
                return None;
            };
            if joints.len() != posed.len() || weights.len() != posed.len() {
                return None;
            }
            for ((vertex, joints), weights) in posed.iter_mut().zip(joints).zip(weights) {
                let rest = Vec3::from_array(*vertex);
                let world = joints.iter().zip(weights).try_fold(
                    Vec3::ZERO,
                    |world, (&index, &weight)| {
                        Some(
                            world
                                + matrices.get(usize::from(index))?.transform_point3(rest) * weight,
                        )
                    },
                )?;
                *vertex = world.to_array();
            }
        }
        None => {
            for vertex in posed {
                *vertex = part
                    .transform
                    .transform_point(Vec3::from_array(*vertex))
                    .to_array();
            }
        }
    }
    Some(())
}

struct Intersection {
    triangle: usize,
    indices: [usize; 3],
    distance: f32,
    barycentric: [f32; 3],
    points: [Vec3; 3],
}

fn intersect(
    mesh: &Mesh,
    points: &[[f32; 3]],
    ray: &Ray,
    max_distance: f32,
) -> Option<Intersection> {
    let mut distance = max_distance;
    super::contours::triangles(mesh, points.len())
        .filter_map(|(triangle, indices)| {
            let [a, b, c] = indices.map(|index| points.get(index).copied());
            let (a, b, c) = (a?, b?, c?);
            let (hit, barycentric) =
                local_ray_intersection_with_triangle(a.into(), b.into(), c.into(), ray)?;
            if !(hit.time_of_impact > 0.0 && hit.time_of_impact < distance) {
                return None;
            }
            distance = hit.time_of_impact;
            Some(Intersection {
                triangle,
                indices,
                distance,
                barycentric: barycentric.to_array(),
                points: [a, b, c].map(Vec3::from_array),
            })
        })
        .last()
}

#[derive(Component)]
struct TriangleLabel;

#[derive(Component)]
struct HighlightEdge(usize);

pub(super) fn spawn_hud(commands: &mut Commands) {
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            right: px(12),
            bottom: px(68),
            max_width: percent(75),
            padding: UiRect::axes(px(9), px(6)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.025, 0.03, 0.045, 0.88)),
        Text::new(""),
        TextFont::from_font_size(14.0),
        TextColor(Color::WHITE),
        TriangleLabel,
        Visibility::Hidden,
    ));
    for edge in 0..3 {
        commands.spawn((
            Node {
                position_type: PositionType::Absolute,
                ..default()
            },
            UiTransform::default(),
            BackgroundColor(Color::srgb(1.0, 0.77, 0.23)),
            HighlightEdge(edge),
            Visibility::Hidden,
        ));
    }
}

fn update_hud(
    inspection: Res<Inspection>,
    mut label: Query<(&mut Text, &mut Visibility), With<TriangleLabel>>,
    mut edges: Query<
        (&HighlightEdge, &mut Node, &mut UiTransform, &mut Visibility),
        Without<TriangleLabel>,
    >,
) {
    let Ok((mut text, mut visibility)) = label.single_mut() else {
        return;
    };
    match &inspection.hover {
        Some(hit) => {
            let [a, b, c] = hit.vertices;
            let [x, y, z] = hit.world;
            let mut line = format!(
                "{} · Triangle {} · Vertices {a}, {b}, {c}\nX {x:.4}   Y {y:.4}   Z {z:.4}",
                hit.mesh, hit.triangle
            );
            if let Some([u, v]) = hit.uv {
                use std::fmt::Write;
                let _ = write!(line, "   U {u:.4}   V {v:.4}");
            }
            text.set_if_neq(Text::new(line));
            *visibility = Visibility::Inherited;
        }
        None => *visibility = Visibility::Hidden,
    }
    let outline = inspection.hover.as_ref().and_then(|hit| hit.outline);
    for (edge, mut node, mut transform, mut visibility) in &mut edges {
        match outline {
            Some(points) => {
                super::orientation::place_segment(
                    points[edge.0],
                    points[(edge.0 + 1) % 3],
                    &mut node,
                    &mut transform,
                );
                *visibility = Visibility::Inherited;
            }
            None => *visibility = Visibility::Hidden,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::asset::{AssetEvent, RenderAssetUsages};
    use bevy::mesh::{Indices, PrimitiveTopology};
    use bevy::pbr::wireframe::Wireframe;

    #[test]
    fn t_toggles_contours_and_new_triangle_meshes_inherit_the_mode() {
        let mut app = App::new();
        let mut meshes = Assets::<Mesh>::default();
        let handle = meshes.add(Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        ));
        let lines = meshes.add(Mesh::new(
            PrimitiveTopology::LineList,
            RenderAssetUsages::default(),
        ));
        app.insert_resource(meshes)
            .add_message::<AssetEvent<Mesh>>()
            .insert_resource(ViewerConfig {
                report_mode: false,
                debug_scene: false,
                interactive: true,
                flat: false,
                asset_file: String::new(),
                status: String::new(),
                control: None,
            })
            .insert_resource(Inspection {
                available: true,
                native_wireframe: true,
                ..default()
            })
            .init_resource::<ButtonInput<KeyCode>>()
            .add_systems(Update, (toggle, crate::contours::update).chain());
        let first = app.world_mut().spawn(Mesh3d(handle.clone())).id();
        let line = app.world_mut().spawn(Mesh3d(lines)).id();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyT);
        app.update();
        assert!(app.world().get::<Wireframe>(first).is_some());
        assert!(app.world().get::<Wireframe>(line).is_none());
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.clear_just_pressed(KeyCode::KeyT);
            keys.release(KeyCode::KeyT);
        }
        let next = app.world_mut().spawn(Mesh3d(handle)).id();
        app.update();
        assert!(app.world().get::<Wireframe>(next).is_some());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyT);
        app.update();
        assert!(app.world().get::<Wireframe>(first).is_none());
        assert!(app.world().get::<Wireframe>(next).is_none());
    }

    #[test]
    fn indexed_and_unindexed_triangles_report_the_nearest_surface() {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let ray = Ray::new([0.25, 0.25, 3.0].into(), [0.0, 0.0, -1.0].into());
        for indexed in [false, true] {
            if indexed {
                mesh.insert_indices(Indices::U16(vec![0, 1, 2, 3, 4, 5]));
            }
            let hit = intersect(&mesh, &points, &ray, f32::INFINITY).unwrap();
            assert_eq!(hit.triangle, 1);
            assert_eq!(hit.indices, [3, 4, 5]);
            assert_eq!(hit.distance, 2.0);
            assert_eq!(hit.barycentric, [0.5, 0.25, 0.25]);
        }
        assert!(intersect(&mesh, &points, &ray, 1.9).is_none());
    }
}
