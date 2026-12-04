//! The wardrobe: `U` and one button in the controls card swap a paired bank slot
//! between its dressed and undressed assets. Both go through the slot loader, so
//! the camera, the light rig and the playback state stay where the operator put them.

use bevy::prelude::*;
use bevy::ui::{BorderColor, ComputedNode, Display, UiGlobalTransform};

use crate::bank::{self, Dress};
use crate::{plain_left_press, request_slot, ViewerConfig, WatchState};

const AMBER: Color = Color::srgb(0.95, 0.77, 0.2);
const IDLE: Color = Color::srgba(1.0, 0.82, 0.15, 0.12);
const HOVER: Color = Color::srgba(1.0, 0.82, 0.15, 0.3);

/// The button: its node is the hit area and carries the label.
#[derive(Component)]
pub(crate) struct WardrobeButton;

#[derive(Default, Resource)]
pub(crate) struct ButtonGesture {
    pub(crate) held: bool,
}

type HitArea<'w, 's> = Query<
    'w,
    's,
    (
        &'static ComputedNode,
        &'static UiGlobalTransform,
        &'static InheritedVisibility,
    ),
    With<WardrobeButton>,
>;

/// What a press shows: the other half of the pair that is on screen or loading.
fn next_action(dress: Dress) -> &'static str {
    match dress.opposite() {
        Dress::Undressed => "Show undressed (U)",
        Dress::Dressed => "Show dressed (U)",
    }
}

/// Add the button to the controls card. It leaves the layout until a paired slot is committed.
pub(crate) fn spawn(card: &mut ChildSpawnerCommands) {
    card.spawn((
        Node {
            margin: UiRect::top(Val::Px(6.0)),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BorderColor::all(AMBER),
        BackgroundColor(IDLE),
        Text::new(""),
        TextFont {
            font_size: bevy::text::FontSize::Px(13.0),
            ..default()
        },
        TextColor(AMBER),
        WardrobeButton,
    ));
}

/// The cursor is on the button and the card shows it. The rect and the cursor
/// are both physical pixels, so a scaled window still hits.
fn hovered(windows: &Query<&Window>, button: &HitArea) -> bool {
    let (Ok(window), Ok((node, transform, visible))) = (windows.single(), button.single()) else {
        return false;
    };
    visible.get()
        && window
            .physical_cursor_position()
            .is_some_and(|cursor| node.contains_point(*transform, cursor))
}

/// `U`, or a plain left press on the button, stages the other half of the committed slot.
pub(crate) fn input(
    config: Res<ViewerConfig>,
    (keys, buttons): (Res<ButtonInput<KeyCode>>, Res<ButtonInput<MouseButton>>),
    windows: Query<&Window>,
    button: HitArea,
    mut gesture: ResMut<ButtonGesture>,
    bank: Option<ResMut<bank::Bank>>,
    watch: Option<ResMut<WatchState>>,
) {
    if buttons.just_released(MouseButton::Left) || !buttons.pressed(MouseButton::Left) {
        gesture.held = false;
    }
    if !config.interactive {
        return;
    }
    let (Some(mut bank), Some(mut watch)) = (bank, watch) else {
        return;
    };
    let clicked = plain_left_press(&buttons, &keys) && hovered(&windows, &button);
    if !keys.just_pressed(KeyCode::KeyU) && !clicked {
        return;
    }
    let Some(target) = bank.wardrobe_toggle() else {
        return;
    };
    gesture.held |= clicked && buttons.pressed(MouseButton::Left);
    if let Err(error) = request_slot(&mut bank, &mut watch, target) {
        bank.error = Some(error);
    }
}

/// Keep the button on the committed slot: out of the layout for an unpaired slot or
/// the inspection asset, otherwise labelled with its next action and lit under the cursor.
pub(crate) fn show(
    bank: Option<Res<bank::Bank>>,
    windows: Query<&Window>,
    button: HitArea,
    mut visuals: Query<(&mut Node, &mut Text, &mut BackgroundColor), With<WardrobeButton>>,
) {
    let dress = bank.as_ref().and_then(|bank| bank.dress(bank.committed()));
    let colour = match dress.is_some() && hovered(&windows, &button) {
        true => HOVER,
        false => IDLE,
    };
    for (mut node, mut text, mut background) in &mut visuals {
        let (display, label) = match dress {
            Some(dress) => (Display::Flex, next_action(dress)),
            None => (Display::None, ""),
        };
        if node.display != display {
            node.display = display;
        }
        if text.0 != label {
            text.0 = label.to_owned();
        }
        if background.0 != colour {
            background.0 = colour;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use bevy::input::mouse::{MouseMotion, MouseWheel};

    use super::*;
    use crate::bank::Selection;
    use crate::{orbit_controls, timeline, OrbitCamera, WatchFiles};

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    /// A fresh directory per call: the tests run on parallel threads.
    fn temp_dir(name: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sculpto-wardrobe-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// A bank whose first slot pairs the two synthetic fixtures: `tier1.glb` stands
    /// in for the body. Both carry no clip, so every half is a rest view.
    fn fixture_bank(paired: bool) -> bank::Bank {
        let dir = temp_dir("bank");
        let path = dir.join("bank.json");
        let fixture = fixtures();
        let slot = |name: &str, undressed: Option<&str>| {
            serde_json::json!({
                "name": name,
                "asset": fixture.join("synthetic.glb"),
                "clip": null,
                "undressed": undressed.map(|asset| fixture.join(asset)),
            })
        };
        let slots = vec![
            slot("Outfit", paired.then_some("tier1.glb")),
            slot("Plain", None),
        ];
        std::fs::write(
            &path,
            serde_json::json!({ "version": 1, "slots": slots }).to_string(),
        )
        .expect("bank manifest");
        let loaded = bank::Bank::load(&path).expect("the bank loads");
        std::fs::remove_dir_all(dir).expect("temp bank dir removed");
        loaded
    }

    fn watch(dir: &Path) -> WatchState {
        WatchState {
            files: WatchFiles {
                dir: dir.to_path_buf(),
                stage: "synthetic".into(),
                staging_dir: dir.join("staging"),
                seq: 0,
                seen: None,
            },
            pending: None,
            current_root: None,
            current_seq: None,
            home: Vec3::ZERO,
            scale: 1.0,
            elapsed: 0.0,
            next_poll: 0.5,
            exit_after: None,
            sha: String::new(),
            note: String::new(),
            failed: false,
            ready: true,
            last_line: String::new(),
        }
    }

    /// The button as the controls card holds it, a window with a movable cursor and
    /// the two systems; no UI plugin, so the hit rect is given directly.
    struct Scene {
        app: App,
        window: Entity,
        button: Entity,
        dir: PathBuf,
    }

    impl Drop for Scene {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn scene(bank: bank::Bank, interactive: bool) -> Scene {
        let dir = temp_dir("watch");
        std::fs::create_dir_all(dir.join("staging")).expect("staging dir");
        let mut app = App::new();
        app.insert_resource(ViewerConfig {
            report_mode: false,
            debug_scene: false,
            interactive,
            flat: false,
            asset_file: String::new(),
            status: "InProgress".into(),
            control: None,
        })
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<ButtonGesture>()
        .insert_resource(bank)
        .insert_resource(watch(&dir))
        .add_systems(Update, (input, show).chain());
        let window = app.world_mut().spawn(Window::default()).id();
        let button = app
            .world_mut()
            .spawn((
                Node::default(),
                BackgroundColor(IDLE),
                Text::new(""),
                ComputedNode {
                    size: Vec2::new(200.0, 24.0),
                    ..Default::default()
                },
                UiGlobalTransform::default(),
                InheritedVisibility::VISIBLE,
                WardrobeButton,
            ))
            .id();
        Scene {
            app,
            window,
            button,
            dir,
        }
    }

    impl Scene {
        fn cursor(&mut self, at: Option<Vec2>) {
            self.app
                .world_mut()
                .entity_mut(self.window)
                .get_mut::<Window>()
                .expect("the window")
                .set_cursor_position(at);
        }

        fn key(&mut self, key: KeyCode) {
            let mut keys = self.app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.clear();
            keys.release_all();
            keys.press(key);
        }

        fn click(&mut self) {
            let mut buttons = self
                .app
                .world_mut()
                .resource_mut::<ButtonInput<MouseButton>>();
            buttons.clear();
            buttons.release_all();
            buttons.press(MouseButton::Left);
        }

        /// A new frame with nothing pressed, as the input plugin leaves it after one update.
        fn release(&mut self) {
            let mut keys = self.app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.clear();
            keys.release_all();
            let mut buttons = self
                .app
                .world_mut()
                .resource_mut::<ButtonInput<MouseButton>>();
            buttons.clear();
            buttons.release_all();
        }

        fn card_shown(&mut self, shown: bool) {
            let visibility = if shown {
                InheritedVisibility::VISIBLE
            } else {
                InheritedVisibility::HIDDEN
            };
            *self
                .app
                .world_mut()
                .get_mut::<InheritedVisibility>(self.button)
                .expect("the button") = visibility;
        }

        fn bank(&self) -> &bank::Bank {
            self.app.world().resource::<bank::Bank>()
        }

        fn watch(&self) -> &WatchState {
            self.app.world().resource::<WatchState>()
        }

        fn label(&self) -> &str {
            &self
                .app
                .world()
                .get::<Text>(self.button)
                .expect("the button")
                .0
        }

        fn display(&self) -> Display {
            self.app
                .world()
                .get::<Node>(self.button)
                .expect("the button")
                .display
        }

        fn background(&self) -> Color {
            self.app
                .world()
                .get::<BackgroundColor>(self.button)
                .expect("the button")
                .0
        }
    }

    #[test]
    fn u_stages_the_other_half_of_the_committed_slot() {
        let mut scene = scene(fixture_bank(true), true);
        let fixture = fixtures()
            .join("tier1.glb")
            .canonicalize()
            .expect("the undressed fixture")
            .parent()
            .expect("its directory")
            .to_path_buf();
        scene.app.update();
        assert_eq!(scene.label(), "Show undressed (U)");
        assert_eq!(scene.display(), Display::Flex);

        scene.key(KeyCode::KeyU);
        scene.app.update();
        assert_eq!(scene.bank().requested, Some(Selection::Undressed(0)));
        assert_eq!(
            scene.bank().current,
            Selection::Slot(0),
            "the dressed half stays on screen until the other loads"
        );
        assert_eq!(scene.watch().files.dir, fixture);
        assert_eq!(scene.watch().files.stage, "tier1");
        assert_eq!(scene.watch().next_poll, 0.0, "the next tick polls at once");
        assert!(scene.watch().files.seen.is_none());
        assert_eq!(
            scene.label(),
            "Show dressed (U)",
            "the button offers the way back while the half loads"
        );

        scene.key(KeyCode::KeyU);
        scene.app.update();
        assert_eq!(
            scene.bank().requested,
            Some(Selection::Slot(0)),
            "a second press turns back before the first arrives"
        );
        assert_eq!(scene.watch().files.stage, "synthetic");
        assert_eq!(scene.label(), "Show undressed (U)");
    }

    #[test]
    fn a_plain_left_press_on_the_button_is_the_same_operation() {
        let mut scene = scene(fixture_bank(true), true);
        scene.app.update();
        assert_eq!(scene.background(), IDLE);

        scene.cursor(Some(Vec2::new(10.0, 5.0)));
        scene.app.update();
        assert_eq!(
            scene.background(),
            HOVER,
            "the button lights under the cursor"
        );
        scene.click();
        scene.app.update();
        assert_eq!(scene.bank().requested, Some(Selection::Undressed(0)));
        scene.release();
        scene.app.update();

        scene.cursor(Some(Vec2::new(600.0, 400.0)));
        scene.click();
        scene.app.update();
        assert_eq!(
            scene.bank().requested,
            Some(Selection::Undressed(0)),
            "a press beside the button changes nothing"
        );
        assert_eq!(scene.background(), IDLE);
        scene.release();
        scene.app.update();

        scene.card_shown(false);
        scene.cursor(Some(Vec2::new(10.0, 5.0)));
        scene.click();
        scene.app.update();
        assert_eq!(
            scene.bank().requested,
            Some(Selection::Undressed(0)),
            "a hidden card takes no click"
        );
        scene.release();
    }

    #[test]
    fn a_modified_left_press_on_the_button_does_not_swap_the_slot() {
        for key in [KeyCode::ShiftLeft, KeyCode::ControlRight] {
            let mut scene = scene(fixture_bank(true), true);
            scene.cursor(Some(Vec2::new(10.0, 5.0)));
            scene.key(key);
            scene.click();
            scene.app.update();
            assert_eq!(scene.bank().requested, None, "{key:?} belongs to the scene");
        }
    }

    #[test]
    fn a_drag_started_on_the_button_leaves_the_camera_until_release() {
        let mut scene = scene(fixture_bank(true), true);
        let eye = Vec3::new(0.0, 1.0, 3.0);
        scene
            .app
            .insert_resource(OrbitCamera::looking_at(eye, Vec3::Y))
            .init_resource::<Time>()
            .init_resource::<timeline::Timeline>()
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_systems(Update, orbit_controls.after(input));
        let camera = scene
            .app
            .world_mut()
            .spawn((Camera3d::default(), Transform::from_translation(eye)))
            .id();
        let motion = MouseMotion {
            delta: Vec2::new(60.0, 18.0),
        };
        scene.cursor(Some(Vec2::new(10.0, 5.0)));
        scene.click();
        scene.app.world_mut().write_message(motion);
        scene.app.update();
        assert_eq!(scene.bank().requested, Some(Selection::Undressed(0)));
        assert_eq!(
            scene
                .app
                .world()
                .get::<Transform>(camera)
                .unwrap()
                .translation,
            eye
        );

        scene.cursor(Some(Vec2::new(600.0, 400.0)));
        scene
            .app
            .world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
        scene.app.world_mut().write_message(motion);
        scene.app.update();
        assert_eq!(
            scene
                .app
                .world()
                .get::<Transform>(camera)
                .unwrap()
                .translation,
            eye
        );

        scene.release();
        scene.app.update();
        scene.click();
        scene.app.world_mut().write_message(motion);
        scene.app.update();
        assert_ne!(
            scene
                .app
                .world()
                .get::<Transform>(camera)
                .unwrap()
                .translation,
            eye
        );
    }

    #[test]
    fn an_unpaired_slot_and_the_inspection_asset_have_no_wardrobe() {
        let mut plain = scene(fixture_bank(false), true);
        plain.app.update();
        assert_eq!(
            plain.display(),
            Display::None,
            "no button for an unpaired bank"
        );
        plain.key(KeyCode::KeyU);
        plain.app.update();
        assert_eq!(plain.bank().requested, None);

        let paired = {
            let mut paired = fixture_bank(true);
            paired.current = Selection::Inspection;
            paired
        };
        let mut cut = scene(paired, true);
        cut.app.update();
        assert_eq!(cut.display(), Display::None, "Ctrl+0 keeps its own asset");
        cut.key(KeyCode::KeyU);
        cut.app.update();
        assert_eq!(cut.bank().requested, None);
        cut.release();
        cut.app.world_mut().resource_mut::<bank::Bank>().current = Selection::Undressed(0);
        cut.app.update();
        assert_eq!(cut.display(), Display::Flex);
        assert_eq!(cut.label(), "Show dressed (U)");
    }

    #[test]
    fn u_is_inert_headless_and_a_missing_half_keeps_the_dressed_view() {
        let mut headless = scene(fixture_bank(true), false);
        headless.key(KeyCode::KeyU);
        headless.app.update();
        assert_eq!(
            headless.bank().requested,
            None,
            "the key belongs to the interactive window"
        );

        let mut missing = scene(fixture_bank(true), true);
        let gone = fixtures().join("absent.glb");
        missing.app.world_mut().resource_mut::<bank::Bank>().slots[0]
            .undressed
            .as_mut()
            .expect("paired slot")
            .asset = gone.clone();
        missing.key(KeyCode::KeyU);
        missing.app.update();
        assert_eq!(missing.bank().requested, None, "nothing is staged");
        assert_eq!(
            missing.bank().current,
            Selection::Slot(0),
            "the dressed view stays"
        );
        let error = missing
            .bank()
            .error
            .clone()
            .expect("the missing file is reported");
        assert!(error.contains("absent.glb"), "{error}");
    }
}
