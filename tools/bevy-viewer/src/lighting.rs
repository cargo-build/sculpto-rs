//! Daylight, single-key and unlit review lighting for both viewer modes.

use bevy::input::mouse::MouseMotion;
use bevy::prelude::*;

use crate::{wardrobe, ViewerConfig};

const DAYLIGHT_AMBIENT: f32 = 280.0;
const SINGLE_KEY_AMBIENT: f32 = 125.0;
// Keep the aimable sun dominant over skylight/bounce so Shift+LMB sweeps clear light and shadow.
const DAYLIGHT_SUN_SCALE: f32 = 0.85;
const SKY_ELEVATION: f32 = 24.0_f32.to_radians();
const SKY_ILLUMINANCE: f32 = 220.0;
const BOUNCE_ILLUMINANCE: f32 = 240.0;

#[derive(Component)]
struct KeyLight;

#[derive(Component)]
struct DaylightFill;

/// Matte surface for inspecting the sun's cast shadow.
#[derive(Component)]
pub(super) struct ReviewGround;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RigMode {
    #[default]
    Daylight,
    SingleKey,
}

#[derive(Resource, Clone, Copy)]
struct ReviewLighting {
    rig: RigMode,
    flat: bool,
    ambient_override: Option<f32>,
    shadow_maps_enabled: bool,
    sun: SunOrbit,
}

impl ReviewLighting {
    fn from_vars(get: impl Fn(&str) -> Option<String>) -> Self {
        let rig = match (
            get("SCULPTO_VIEWER_SINGLE_KEY").as_deref(),
            get("SCULPTO_VIEWER_THREE_POINT").as_deref(),
        ) {
            (Some("1"), _) | (_, Some("0")) => RigMode::SingleKey,
            _ => RigMode::default(),
        };
        let ambient_override = get("SCULPTO_VIEWER_AMBIENT")
            .and_then(|value| value.parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value >= 0.0);
        let elevation = get("SCULPTO_VIEWER_SUN_ELEVATION_DEG")
            .and_then(|value| value.parse().ok())
            .unwrap_or(SunOrbit::DEFAULT_ELEVATION_DEG);
        Self {
            rig,
            flat: get("SCULPTO_VIEWER_FLAT").is_some(),
            ambient_override,
            shadow_maps_enabled: get("SCULPTO_VIEWER_NO_SHADOWS").is_none(),
            sun: SunOrbit::new(elevation),
        }
    }

    fn ambient(self) -> GlobalAmbientLight {
        let (color, default_brightness) = match self.rig {
            RigMode::Daylight => (Color::srgb(0.94, 0.97, 1.0), DAYLIGHT_AMBIENT),
            RigMode::SingleKey => (Color::srgb(0.88, 0.93, 1.0), SINGLE_KEY_AMBIENT),
        };
        let brightness = match self.flat {
            true => 0.0,
            false => self.ambient_override.unwrap_or(default_brightness),
        };
        GlobalAmbientLight {
            color,
            brightness,
            ..default()
        }
    }

    fn sunlight(self) -> (Color, f32) {
        let (color, illuminance) = self.sun.lighting();
        let scale = match self.rig {
            RigMode::Daylight => DAYLIGHT_SUN_SCALE,
            RigMode::SingleKey => 1.0,
        };
        (color, illuminance * scale)
    }
}

#[derive(Clone, Copy)]
struct SunOrbit {
    azimuth: f32,
    elevation: f32,
}

impl SunOrbit {
    const DEFAULT_ELEVATION_DEG: f32 = 55.0;
    const MIN_ELEVATION: f32 = 2.0_f32.to_radians();
    const MAX_ELEVATION: f32 = 83.0_f32.to_radians();

    fn new(elevation_degrees: f32) -> Self {
        let degrees = match elevation_degrees.is_finite() {
            true => elevation_degrees,
            false => Self::DEFAULT_ELEVATION_DEG,
        };
        Self {
            azimuth: 3.0_f32.atan2(2.0),
            elevation: degrees
                .to_radians()
                .clamp(Self::MIN_ELEVATION, Self::MAX_ELEVATION),
        }
    }

    fn aim(&mut self, delta: Vec2) {
        self.azimuth -= delta.x * 0.005;
        self.elevation =
            (self.elevation - delta.y * 0.005).clamp(Self::MIN_ELEVATION, Self::MAX_ELEVATION);
    }

    fn transform(self) -> Transform {
        let (height, horizontal) = self.elevation.sin_cos();
        let (east, north) = self.azimuth.sin_cos();
        let toward_sun = Vec3::new(horizontal * east, height, horizontal * north);
        Transform::IDENTITY.looking_to(-toward_sun, Vec3::Y)
    }

    fn lighting(self) -> (Color, f32) {
        let height = (self.elevation.to_degrees() / 45.0).clamp(0.0, 1.0);
        let daylight = height * height * (3.0 - 2.0 * height);
        let color = Color::linear_rgb(1.0, 0.40 + 0.60 * daylight, 0.18 + 0.82 * daylight);
        let illuminance = 3_500.0 + 3_000.0 * daylight;
        (color, illuminance)
    }
}

/// Materials flattened by the review, so switching back restores them.
#[derive(Resource, Default)]
struct FlatFlipped(Vec<AssetId<StandardMaterial>>);

/// Install the same rig and schedule for the window and offscreen camera.
pub(super) fn install(app: &mut App, get: impl Fn(&str) -> Option<String>) {
    let lighting = ReviewLighting::from_vars(get);
    app.insert_resource(lighting)
        .insert_resource(lighting.ambient())
        .init_resource::<FlatFlipped>()
        .add_systems(Startup, spawn_lights)
        .add_systems(
            Update,
            (
                light_controls.after(wardrobe::input),
                (apply_review_lighting, apply_flat_mode).after(light_controls),
            ),
        );
}

fn spawn_lights(mut commands: Commands, lighting: Res<ReviewLighting>) {
    let (color, illuminance) = lighting.sunlight();
    commands.spawn((
        KeyLight,
        DirectionalLight {
            color,
            illuminance,
            shadow_maps_enabled: lighting.shadow_maps_enabled,
            ..default()
        },
        lighting.sun.transform(),
    ));

    // Keep skylight fixed as the sun moves so grazing sunlight retains readable shadows.
    let (height, horizontal) = SKY_ELEVATION.sin_cos();
    for azimuth in [45.0_f32, 135.0, 225.0, 315.0] {
        let (east, north) = azimuth.to_radians().sin_cos();
        let toward_sky = Vec3::new(horizontal * east, height, horizontal * north);
        commands.spawn((
            DaylightFill,
            DirectionalLight {
                color: Color::linear_rgb(0.85, 0.92, 1.0),
                illuminance: SKY_ILLUMINANCE,
                ..default()
            },
            Transform::IDENTITY.looking_to(-toward_sky, Vec3::Y),
        ));
    }
    commands.spawn((
        DaylightFill,
        DirectionalLight {
            color: Color::linear_rgb(1.0, 0.90, 0.78),
            illuminance: BOUNCE_ILLUMINANCE,
            ..default()
        },
        Transform::IDENTITY.looking_to(Vec3::Y, Vec3::Z),
    ));
}

fn light_controls(
    config: Res<ViewerConfig>,
    wardrobe: Res<wardrobe::ButtonGesture>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut motion: MessageReader<MouseMotion>,
    mut lighting: ResMut<ReviewLighting>,
) {
    if !config.interactive {
        return;
    }
    if keys.just_pressed(KeyCode::KeyL) {
        lighting.flat = !lighting.flat;
    }
    if keys.just_pressed(KeyCode::F3) {
        lighting.rig = match lighting.rig {
            RigMode::Daylight => RigMode::SingleKey,
            RigMode::SingleKey => RigMode::Daylight,
        };
    }
    let delta: Vec2 = motion.read().map(|event| event.delta).sum();
    if delta != Vec2::ZERO
        && keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight])
        && buttons.pressed(MouseButton::Left)
        && !wardrobe.held
    {
        lighting.sun.aim(delta);
    }
}

#[allow(clippy::type_complexity)]
fn apply_review_lighting(
    lighting: Res<ReviewLighting>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut sun: Query<(&mut Transform, &mut DirectionalLight), With<KeyLight>>,
    mut review: Query<
        (&mut Visibility, Has<DaylightFill>),
        Or<(With<KeyLight>, With<DaylightFill>, With<ReviewGround>)>,
    >,
) {
    if !lighting.is_changed() {
        return;
    }
    *ambient = lighting.ambient();
    if let Ok((mut transform, mut light)) = sun.single_mut() {
        *transform = lighting.sun.transform();
        (light.color, light.illuminance) = lighting.sunlight();
    }
    for (mut visibility, is_fill) in &mut review {
        let visible = !lighting.flat && (!is_fill || lighting.rig == RigMode::Daylight);
        visibility.set_if_neq(match visible {
            true => Visibility::Inherited,
            false => Visibility::Hidden,
        });
    }
}

// Runs every frame because glTF materials stream in after startup.
fn apply_flat_mode(
    lighting: Res<ReviewLighting>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut flipped: ResMut<FlatFlipped>,
) {
    if lighting.flat {
        for (id, material) in materials.iter_mut() {
            if !material.unlit {
                material.unlit = true;
                flipped.0.push(id);
            }
        }
    } else {
        for id in flipped.0.drain(..) {
            if let Some(mut material) = materials.get_mut(id) {
                material.unlit = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use bevy::input::keyboard::{Key, KeyboardFocusLost, KeyboardInput};
    use bevy::input::ButtonState;
    use bevy::time::Real;

    use super::*;
    use crate::number_entry::{self, NumberEntry, Pick};
    use crate::tests::{press, viewer_config};

    fn viewer(interactive: bool, vars: &[(&str, &str)]) -> App {
        let mut app = App::new();
        app.insert_resource(viewer_config(interactive))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<wardrobe::ButtonGesture>()
            .add_message::<MouseMotion>();
        install(&mut app, |key| {
            vars.iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| (*value).to_owned())
        });
        app.world_mut().spawn((Visibility::Inherited, ReviewGround));
        app.update();
        app
    }

    fn assert_visibility<Tag: Component>(app: &mut App, wanted: Visibility, count: usize) {
        let world = app.world_mut();
        let mut query = world.query_filtered::<&Visibility, With<Tag>>();
        let actual: Vec<_> = query.iter(world).copied().collect();
        assert_eq!(
            actual,
            vec![wanted; count],
            "{}",
            std::any::type_name::<Tag>()
        );
    }

    #[test]
    fn default_rig_shows_the_sun_sky_and_bounce_in_both_viewer_modes() {
        for interactive in [true, false] {
            let mut app = viewer(interactive, &[]);
            assert_visibility::<KeyLight>(&mut app, Visibility::Inherited, 1);
            assert_visibility::<DaylightFill>(&mut app, Visibility::Inherited, 5);
            assert_visibility::<ReviewGround>(&mut app, Visibility::Inherited, 1);
            assert_eq!(
                app.world().resource::<GlobalAmbientLight>().brightness,
                DAYLIGHT_AMBIENT
            );

            let world = app.world_mut();
            let mut key = world.query_filtered::<&DirectionalLight, With<KeyLight>>();
            let sun = key.single(world).expect("sun");
            assert!(sun.shadow_maps_enabled);
            assert!(sun.illuminance > 5_000.0);
            let mut fills = world.query_filtered::<&DirectionalLight, With<DaylightFill>>();
            assert!(fills.iter(world).all(|light| !light.shadow_maps_enabled));
        }
    }

    #[test]
    fn f3_toggles_the_rig_without_consuming_slot_three() {
        let mut app = viewer(true, &[]);
        app.init_resource::<Time<Real>>()
            .init_resource::<NumberEntry>()
            .add_message::<KeyboardInput>()
            .add_message::<KeyboardFocusLost>()
            .add_systems(Update, number_entry::read);

        press(&mut app, KeyCode::Digit3);
        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Digit3,
            logical_key: Key::Character("3".into()),
            state: ButtonState::Pressed,
            text: Some("3".into()),
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert_eq!(
            app.world().resource::<NumberEntry>().pick,
            Some(Pick::Quick(3))
        );
        assert_visibility::<DaylightFill>(&mut app, Visibility::Inherited, 5);

        press(&mut app, KeyCode::F3);
        app.update();
        assert_visibility::<KeyLight>(&mut app, Visibility::Inherited, 1);
        assert_visibility::<DaylightFill>(&mut app, Visibility::Hidden, 5);
        assert_visibility::<ReviewGround>(&mut app, Visibility::Inherited, 1);
        assert_eq!(
            app.world().resource::<GlobalAmbientLight>().brightness,
            125.0
        );

        press(&mut app, KeyCode::F3);
        app.update();
        assert_visibility::<DaylightFill>(&mut app, Visibility::Inherited, 5);
        assert_eq!(
            app.world().resource::<GlobalAmbientLight>().brightness,
            DAYLIGHT_AMBIENT
        );
    }

    #[test]
    fn l_hides_every_review_light_and_ground_then_restores_them() {
        let mut app = viewer(true, &[]);

        press(&mut app, KeyCode::KeyL);
        app.update();
        assert_visibility::<KeyLight>(&mut app, Visibility::Hidden, 1);
        assert_visibility::<DaylightFill>(&mut app, Visibility::Hidden, 5);
        assert_visibility::<ReviewGround>(&mut app, Visibility::Hidden, 1);
        assert_eq!(app.world().resource::<GlobalAmbientLight>().brightness, 0.0);

        press(&mut app, KeyCode::KeyL);
        app.update();
        assert_visibility::<KeyLight>(&mut app, Visibility::Inherited, 1);
        assert_visibility::<DaylightFill>(&mut app, Visibility::Inherited, 5);
        assert_visibility::<ReviewGround>(&mut app, Visibility::Inherited, 1);
        assert_eq!(
            app.world().resource::<GlobalAmbientLight>().brightness,
            DAYLIGHT_AMBIENT
        );
    }

    #[test]
    fn headless_flat_start_ignores_keyboard_shortcuts() {
        let mut app = viewer(false, &[("SCULPTO_VIEWER_FLAT", "1")]);
        press(&mut app, KeyCode::KeyL);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F3);
        app.update();

        assert_visibility::<KeyLight>(&mut app, Visibility::Hidden, 1);
        assert_visibility::<DaylightFill>(&mut app, Visibility::Hidden, 5);
        assert_visibility::<ReviewGround>(&mut app, Visibility::Hidden, 1);
        assert_eq!(
            app.world().resource::<ReviewLighting>().rig,
            RigMode::Daylight
        );
    }

    #[test]
    fn flat_restores_only_the_materials_it_flattened() {
        let mut app = viewer(true, &[("SCULPTO_VIEWER_FLAT", "1")]);
        let (lit, unlit) = {
            let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
            let lit = materials.add(StandardMaterial::default());
            let unlit = materials.add(StandardMaterial {
                unlit: true,
                ..default()
            });
            (lit, unlit)
        };

        app.update();
        app.update();
        let materials = app.world().resource::<Assets<StandardMaterial>>();
        assert!(materials.get(&lit).expect("streamed material").unlit);
        assert_eq!(app.world().resource::<FlatFlipped>().0, [lit.id()]);

        press(&mut app, KeyCode::KeyL);
        app.update();
        let materials = app.world().resource::<Assets<StandardMaterial>>();
        assert!(!materials.get(&lit).expect("restored material").unlit);
        assert!(
            materials
                .get(&unlit)
                .expect("authored unlit material")
                .unlit
        );
        assert!(app.world().resource::<FlatFlipped>().0.is_empty());
    }

    #[test]
    fn either_single_key_override_starts_with_the_legacy_rig() {
        for (key, value) in [
            ("SCULPTO_VIEWER_SINGLE_KEY", "1"),
            ("SCULPTO_VIEWER_THREE_POINT", "0"),
        ] {
            let mut app = viewer(false, &[(key, value)]);
            assert_visibility::<KeyLight>(&mut app, Visibility::Inherited, 1);
            assert_visibility::<DaylightFill>(&mut app, Visibility::Hidden, 5);
            assert_eq!(
                app.world().resource::<GlobalAmbientLight>().brightness,
                125.0
            );
            let world = app.world_mut();
            let mut key = world.query_filtered::<&DirectionalLight, With<KeyLight>>();
            assert_eq!(key.single(world).expect("sun").illuminance, 6_500.0);
        }
    }

    #[test]
    fn ambient_and_sun_overrides_apply_to_both_rigs() {
        let mut app = viewer(
            true,
            &[
                ("SCULPTO_VIEWER_AMBIENT", "0"),
                ("SCULPTO_VIEWER_SUN_ELEVATION_DEG", "24"),
                ("SCULPTO_VIEWER_NO_SHADOWS", "1"),
            ],
        );
        for input in [KeyCode::Digit3, KeyCode::F3] {
            press(&mut app, input);
            app.update();
            assert_eq!(app.world().resource::<GlobalAmbientLight>().brightness, 0.0);
            let world = app.world_mut();
            let mut key = world.query_filtered::<(&DirectionalLight, &Transform), With<KeyLight>>();
            let (light, transform) = key.single(world).expect("sun");
            assert!(!light.shadow_maps_enabled);
            assert!((transform.back().y - 24.0_f32.to_radians().sin()).abs() < 1e-5);
        }
    }

    #[test]
    fn sunlight_is_white_high_up_and_warmer_and_dimmer_near_the_horizon() {
        let (high, high_lux) = SunOrbit::new(55.0).lighting();
        let (middle, middle_lux) = SunOrbit::new(25.0).lighting();
        let (low, low_lux) = SunOrbit::new(6.0).lighting();
        let [high, middle, low] = [high, middle, low].map(|color| color.to_linear());

        assert_eq!([high.red, high.green, high.blue], [1.0; 3]);
        assert!(low.blue < low.green && low.green < low.red);
        assert!(low.blue < middle.blue && middle.blue < high.blue);
        assert!(low_lux < middle_lux && middle_lux < high_lux);
        assert_eq!(SunOrbit::new(-10.0).elevation, SunOrbit::MIN_ELEVATION);
        assert_eq!(SunOrbit::new(90.0).elevation, SunOrbit::MAX_ELEVATION);
    }

    #[test]
    fn shift_drag_updates_sun_direction_and_lighting_in_the_same_frame() {
        let mut app = viewer(true, &[]);
        let world = app.world_mut();
        let mut key = world.query_filtered::<(&DirectionalLight, &Transform), With<KeyLight>>();
        let (light, transform) = key.single(world).expect("sun");
        let (high_lux, high_direction) = (light.illuminance, transform.back());

        press(&mut app, KeyCode::ShiftLeft);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(150.0, (55.0_f32 - 6.0).to_radians() / 0.005),
        });
        app.update();

        let (light, transform) = key.single(app.world()).expect("aimed sun");
        let direction = transform.back();
        assert!((direction.y - 6.0_f32.to_radians().sin()).abs() < 1e-5);
        assert!(
            (direction.x.atan2(direction.z) - high_direction.x.atan2(high_direction.z) + 0.75)
                .abs()
                < 1e-5
        );
        assert!(light.color.to_linear().blue < 0.25);
        assert!(light.illuminance < high_lux);
        assert_visibility::<DaylightFill>(&mut app, Visibility::Inherited, 5);
    }
}
