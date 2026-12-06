use bevy::prelude::*;

const INSET: f32 = 12.0;
const GIZMO_SIZE: f32 = 90.0;
const READOUT_GAP: f32 = 6.0;
const PANEL_COLOR: Color = Color::srgba(0.025, 0.03, 0.045, 0.78);
const CENTER: Vec2 = Vec2::splat(GIZMO_SIZE * 0.5);
const RADIUS: f32 = 28.0;

#[derive(Clone, Copy)]
struct Axis {
    direction: Vec3,
    letter: &'static str,
    color: Color,
    head_on_label: Vec2,
}

const AXES: [Axis; 3] = [
    Axis {
        direction: Vec3::X,
        letter: "X",
        color: Color::srgb(1.0, 0.38, 0.36),
        head_on_label: Vec2::new(1.0, 1.0),
    },
    Axis {
        direction: Vec3::Y,
        letter: "Y",
        color: Color::srgb(0.39, 0.88, 0.45),
        head_on_label: Vec2::new(-1.0, -1.0),
    },
    Axis {
        direction: Vec3::Z,
        letter: "Z",
        color: Color::srgb(0.36, 0.65, 1.0),
        head_on_label: Vec2::new(1.0, -1.0),
    },
];

#[derive(Component)]
struct AxisPiece {
    axis: Axis,
    part: Part,
}

#[derive(Component)]
struct CameraReadout;

enum Part {
    Shaft,
    ArrowWing(f32),
    Label,
}

pub(super) fn spawn(commands: &mut Commands) {
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: px(INSET),
                right: px(INSET),
                width: px(GIZMO_SIZE),
                height: px(GIZMO_SIZE),
                ..default()
            },
            BackgroundColor(PANEL_COLOR),
        ))
        .with_children(|gizmo| {
            for axis in AXES {
                for part in [Part::Shaft, Part::ArrowWing(-1.0), Part::ArrowWing(1.0)] {
                    gizmo.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            ..default()
                        },
                        UiTransform::default(),
                        ZIndex(0),
                        BackgroundColor(axis.color),
                        AxisPiece { axis, part },
                    ));
                }
                gizmo.spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        ..default()
                    },
                    UiTransform::default(),
                    ZIndex(2),
                    Text::new(axis.letter),
                    TextFont::from_font_size(13.0),
                    TextColor(axis.color),
                    AxisPiece {
                        axis,
                        part: Part::Label,
                    },
                ));
            }
        });
    commands.spawn((
        CameraReadout,
        Text::default(),
        TextFont::from_font_size(13.0),
        TextLayout::no_wrap(),
        TextColor(Color::srgb(0.90, 0.93, 0.97)),
        BackgroundColor(PANEL_COLOR),
        Node {
            position_type: PositionType::Absolute,
            top: px(INSET + GIZMO_SIZE + READOUT_GAP),
            right: px(INSET),
            padding: UiRect::axes(px(8), px(4)),
            ..default()
        },
    ));
}

pub(super) fn install(app: &mut App) {
    app.add_systems(Update, orient.after(super::orbit_controls));
}

fn orient(
    cameras: Query<&Transform, With<Camera3d>>,
    mut pieces: Query<(&AxisPiece, &mut Node, &mut UiTransform, &mut ZIndex)>,
    mut readout: Query<&mut Text, With<CameraReadout>>,
) {
    let Ok(camera) = cameras.single() else {
        return;
    };
    let world_to_view = camera.rotation.inverse();
    for (piece, mut node, mut transform, mut depth) in &mut pieces {
        let axis = world_to_view * piece.axis.direction;
        let projected = Vec2::new(axis.x, -axis.y);
        let tip = CENTER + RADIUS * projected;
        let direction = projected.try_normalize().unwrap_or(Vec2::X);
        let arrow_base = tip - direction * 5.5;
        let perpendicular = direction.perp() * 3.2;
        let head_on = projected.length_squared() < 0.045;
        depth.0 = match (axis.z >= 0.0, &piece.part) {
            (_, Part::Label) => 3,
            (true, _) => 2,
            _ => 1,
        };
        match piece.part {
            Part::Label => {
                let offset = match head_on {
                    true => piece.axis.head_on_label * 10.0,
                    false => direction * 10.0,
                };
                let position = tip + offset;
                node.left = px(position.x - 4.5);
                node.top = px(position.y - 7.5);
            }
            Part::Shaft if head_on => {
                place_segment(
                    CENTER - Vec2::X * 1.8,
                    CENTER + Vec2::X * 1.8,
                    &mut node,
                    &mut transform,
                );
            }
            Part::Shaft => place_segment(CENTER, tip, &mut node, &mut transform),
            Part::ArrowWing(_) if head_on => node.width = px(0),
            Part::ArrowWing(side) => {
                place_segment(
                    tip,
                    arrow_base + perpendicular * side,
                    &mut node,
                    &mut transform,
                );
            }
        }
    }

    let Ok(mut readout) = readout.single_mut() else {
        return;
    };
    let current = camera_readout(camera);
    if readout.0 != current {
        readout.0 = current;
    }
}

fn camera_readout(camera: &Transform) -> String {
    let Vec3 { x, y, z } = camera.translation;
    let angles = camera
        .forward()
        .as_vec3()
        .map(|component| component.clamp(-1.0, 1.0).acos().to_degrees());
    format!(
        "Pos        X{x:+7.3}  Y{y:+7.3}  Z{z:+7.3}\nLook (deg) X{:7.1}  Y{:7.1}  Z{:7.1}",
        angles.x, angles.y, angles.z,
    )
}

pub(super) fn place_segment(from: Vec2, to: Vec2, node: &mut Node, transform: &mut UiTransform) {
    let delta = to - from;
    let center = (from + to) * 0.5;
    let length = delta.length();
    node.left = px(center.x - length * 0.5);
    node.top = px(center.y - 1.0);
    node.width = px(length);
    node.height = px(2);
    transform.rotation = Rot2::radians(delta.y.atan2(delta.x));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_readout_uses_world_position_and_forward_axis_angles() {
        let camera = Transform::from_xyz(1.25, -2.0, 3.125);
        assert_eq!(
            camera_readout(&camera),
            "Pos        X +1.250  Y -2.000  Z +3.125\nLook (deg) X   90.0  Y   90.0  Z  180.0",
        );
        let turned = camera.looking_to(Vec3::new(1.0, 0.0, 1.0), Vec3::Y);
        assert_eq!(
            camera_readout(&turned),
            "Pos        X +1.250  Y -2.000  Z +3.125\nLook (deg) X   45.0  Y   90.0  Z   45.0",
        );
    }
}
