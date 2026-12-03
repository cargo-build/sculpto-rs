use bevy::prelude::*;

/// Convert screen drag into camera travel. Axis keys lock the named world coordinate.
pub(super) fn displacement(rotation: Quat, delta: Vec2, keys: &ButtonInput<KeyCode>) -> Vec3 {
    let screen_right = rotation * Vec3::X;
    let screen_up = rotation * Vec3::Y;
    let heading = Vec3::Y.cross(screen_right);
    let (right, up) = match (
        keys.pressed(KeyCode::KeyX),
        keys.pressed(KeyCode::KeyY),
        keys.pressed(KeyCode::KeyZ),
        keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]),
    ) {
        (true, _, _, _) => (facing_right(Vec3::Z, screen_right), Vec3::Y),
        (_, true, _, _) => (screen_right, heading),
        (_, _, true, _) => (facing_right(Vec3::X, screen_right), Vec3::Y),
        (_, _, _, true) => (heading, Vec3::Y),
        _ => (screen_right, screen_up),
    };
    -right * delta.x + up * delta.y
}

fn facing_right(axis: Vec3, screen_right: Vec3) -> Vec3 {
    match screen_right.dot(axis) < -1e-6 {
        true => -axis,
        false => axis,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constrained_pan_uses_both_drag_components_at_any_heading() {
        let drag = Vec2::new(4.0, 7.0);
        for yaw in [0.0, 0.53, std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
            let rotation = Quat::from_euler(bevy::math::EulerRot::YXZ, yaw, 0.6, 0.0);
            for (key, locked) in [
                (KeyCode::KeyX, Vec3::X),
                (KeyCode::KeyY, Vec3::Y),
                (KeyCode::KeyZ, Vec3::Z),
                (KeyCode::ShiftLeft, rotation * Vec3::X),
            ] {
                let mut keys = ButtonInput::default();
                keys.press(key);
                let movement = displacement(rotation, drag, &keys);
                assert!(movement.dot(locked).abs() < 1e-5, "{key:?} {movement}");
                assert!((movement.length() - drag.length()).abs() < 1e-5);
            }
        }
    }
}
