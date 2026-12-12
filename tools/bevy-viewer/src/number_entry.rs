//! Resolve ordered digit presses before asking the bank to load an asset.
use crate::bank::{Bank, Selection};
use bevy::{
    input::{
        keyboard::{KeyboardFocusLost, KeyboardInput},
        ButtonState,
    },
    prelude::*,
};
use std::time::Duration;

const IDLE: Duration = Duration::from_millis(1350);
const QUICK_GAP: Duration = Duration::from_millis(300);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Quick(usize),
    Typed(usize),
}
impl Pick {
    pub fn resolve(self, count: usize, inspection: bool) -> Option<Selection> {
        match self {
            Self::Typed(0) if inspection => Some(Selection::Inspection),
            Self::Typed(n) => count
                .checked_sub(1)
                .map(|last| Selection::Slot(n.min(last))),
            Self::Quick(n) if n < count => Some(Selection::Slot(n)),
            Self::Quick(_) => None,
        }
    }
}
#[derive(Resource, Default)]
pub struct NumberEntry {
    digits: String,
    pending: Option<(Pick, Duration)>,
    bank: Option<(usize, Selection)>,
    control: [bool; 2],
    pub pick: Option<Pick>,
}
impl NumberEntry {
    pub fn hint(&self, bank: Option<&Bank>) -> Option<String> {
        let (pick, _) = self.pending?;
        match pick {
            Pick::Typed(_) => Some(format!("Ctrl · {}", self.digits)),
            Pick::Quick(prefix) => {
                let bank = bank?;
                let start = prefix * 10;
                let choices = bank
                    .slots
                    .iter()
                    .enumerate()
                    .skip(start)
                    .take(10)
                    .map(|(index, slot)| format!("{index} · {}", slot.name))
                    .collect::<Vec<_>>()
                    .join("\n");
                Some(format!(
                    "{prefix} · {}\n{choices}",
                    bank.slots.get(prefix)?.name
                ))
            }
        }
    }

    fn cancel(&mut self) {
        self.pending = None;
        self.digits.clear();
    }
    fn tick(&mut self, now: Duration) {
        self.pick = None;
        if let Some((pick, _)) = self.pending.filter(|(_, deadline)| now >= *deadline) {
            self.pick = Some(pick);
            self.cancel();
        }
    }
    fn event(&mut self, key: KeyCode, pressed: bool, repeat: bool, now: Duration) {
        match key {
            KeyCode::ControlLeft => {
                self.control[0] = pressed;
                return;
            }
            KeyCode::ControlRight => {
                self.control[1] = pressed;
                return;
            }
            _ => {}
        }
        if !pressed || repeat {
            return;
        }
        let digit = match key {
            KeyCode::Digit0 | KeyCode::Numpad0 => 0,
            KeyCode::Digit1 | KeyCode::Numpad1 => 1,
            KeyCode::Digit2 | KeyCode::Numpad2 => 2,
            KeyCode::Digit3 | KeyCode::Numpad3 => 3,
            KeyCode::Digit4 | KeyCode::Numpad4 => 4,
            KeyCode::Digit5 | KeyCode::Numpad5 => 5,
            KeyCode::Digit6 | KeyCode::Numpad6 => 6,
            KeyCode::Digit7 | KeyCode::Numpad7 => 7,
            KeyCode::Digit8 | KeyCode::Numpad8 => 8,
            KeyCode::Digit9 | KeyCode::Numpad9 => 9,
            _ => return,
        };
        let typed = self.control.iter().any(|v| *v);
        let previous = match self.pending {
            Some((Pick::Typed(n), _)) if typed => n,
            Some((Pick::Quick(n), _)) if !typed => n,
            _ => {
                self.cancel();
                0
            }
        };
        let value = previous
            .saturating_mul(10)
            .saturating_add(usize::from(digit));
        if typed {
            self.digits.push(char::from(b'0' + digit));
            self.pending = Some((Pick::Typed(value), now + IDLE));
        } else if value != 0
            && self
                .bank
                .is_some_and(|(count, _)| value.saturating_mul(10) < count)
        {
            self.pending = Some((Pick::Quick(value), now + QUICK_GAP));
        } else {
            self.cancel();
            self.pick = Some(Pick::Quick(value));
        }
    }
}
pub fn read(
    mut entry: ResMut<NumberEntry>,
    bank: Option<Res<Bank>>,
    time: Res<Time<Real>>,
    mut events: MessageReader<KeyboardInput>,
    mut lost: MessageReader<KeyboardFocusLost>,
) {
    let now = time.elapsed();
    let active = bank.as_ref().map(|b| (b.slots.len(), b.committed()));
    if active != entry.bank {
        entry.cancel();
        entry.bank = active;
    }
    entry.tick(now);
    for e in events.read() {
        entry.event(e.key_code, e.state == ButtonState::Pressed, e.repeat, now);
    }
    if lost.read().count() > 0 {
        *entry = NumberEntry::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }
    fn with_bank(count: usize) -> NumberEntry {
        NumberEntry {
            bank: Some((count, Selection::Slot(0))),
            ..default()
        }
    }

    #[test]
    fn quick_prefix_never_stages_the_first_slot() {
        for (second, index) in [
            (KeyCode::Digit0, 10),
            (KeyCode::Digit1, 11),
            (KeyCode::Numpad2, 12),
            (KeyCode::Digit4, 14),
        ] {
            let mut n = with_bank(15);
            n.event(KeyCode::Digit1, true, false, ms(5));
            assert_eq!(n.pick, None);
            n.tick(ms(304));
            assert_eq!(n.pick, None);
            n.event(second, true, false, ms(304));
            assert_eq!(n.pick, Some(Pick::Quick(index)));
            n.tick(ms(604));
            assert_eq!(n.pick, None);
        }
    }

    #[test]
    fn quick_deadline_moves_with_each_digit_of_a_long_slot_number() {
        let mut entry = with_bank(328);
        for (digit, at) in [(KeyCode::Digit3, 0), (KeyCode::Digit2, 220)] {
            entry.tick(ms(at));
            entry.event(digit, true, false, ms(at));
            assert_eq!(entry.pick, None);
        }
        entry.tick(ms(440));
        assert_eq!(entry.pick, None);
        entry.event(KeyCode::Numpad7, true, false, ms(440));
        assert_eq!(entry.pick, Some(Pick::Quick(327)));
        entry.tick(ms(740));
        assert_eq!(entry.pick, None);
    }

    #[test]
    fn ambiguous_prefix_expires_and_repeats_do_not_extend_it() {
        let mut n = with_bank(15);
        n.event(KeyCode::Digit1, true, false, ms(0));
        n.event(KeyCode::Digit1, true, true, ms(250));
        n.tick(ms(300));
        assert_eq!(n.pick, Some(Pick::Quick(1)));
        n.tick(ms(320));
        n.event(KeyCode::Digit2, true, false, ms(320));
        assert_eq!(n.pick, Some(Pick::Quick(2)));
        n.tick(ms(340));
        n.event(KeyCode::Digit1, true, false, ms(340));
        n.event(KeyCode::Digit5, true, false, ms(350));
        assert_eq!(n.pick.and_then(|p| p.resolve(15, true)), None);
    }

    #[test]
    fn short_banks_and_zero_select_immediately() {
        for count in [2, 9, 10] {
            let mut n = with_bank(count);
            n.event(KeyCode::Digit1, true, false, ms(0));
            assert_eq!(n.pick, Some(Pick::Quick(1)));
        }
        let mut n = with_bank(120);
        n.event(KeyCode::Digit0, true, false, ms(0));
        assert_eq!(n.pick, Some(Pick::Quick(0)));
        n.tick(ms(5));
        for key in [KeyCode::Digit1, KeyCode::Digit1, KeyCode::Digit9] {
            n.event(key, true, false, ms(5));
        }
        assert_eq!(n.pick, Some(Pick::Quick(119)));
    }

    #[test]
    fn ctrl_and_plain_prefixes_never_combine() {
        let mut n = with_bank(15);
        n.event(KeyCode::Digit1, true, false, ms(0));
        n.event(KeyCode::ControlLeft, true, false, ms(25));
        n.event(KeyCode::Digit0, true, false, ms(26));
        n.tick(ms(1376));
        assert_eq!(n.pick, Some(Pick::Typed(0)));
    }
    #[test]
    fn timeout_restarts_on_last_digit_and_control_release_does_not_submit() {
        let mut n = NumberEntry::default();
        n.event(KeyCode::ControlLeft, true, false, ms(0));
        n.event(KeyCode::Digit1, true, false, ms(0));
        n.tick(ms(1200));
        n.event(KeyCode::Digit2, true, false, ms(1200));
        n.event(KeyCode::ControlLeft, false, false, ms(1250));
        n.tick(ms(2549));
        assert_eq!(n.digits, "12");
        assert_eq!(n.pick, None);
        n.tick(ms(2550));
        assert_eq!(n.pick, Some(Pick::Typed(12)));
        assert_eq!(n.pick.unwrap().resolve(33, true), Some(Selection::Slot(12)));
    }
    #[test]
    fn leading_zero_disassembly_and_overflow_have_distinct_destinations() {
        assert_eq!(Pick::Quick(0).resolve(33, true), Some(Selection::Slot(0)));
        assert_eq!(
            Pick::Typed(0).resolve(33, true),
            Some(Selection::Inspection)
        );
        assert_eq!(Pick::Typed(10).resolve(33, true), Some(Selection::Slot(10)));
        assert_eq!(
            Pick::Typed(167).resolve(33, true),
            Some(Selection::Slot(32))
        );
        let mut n = NumberEntry::default();
        n.event(KeyCode::ControlRight, true, false, ms(0));
        n.event(KeyCode::Numpad0, true, false, ms(1));
        n.event(KeyCode::Numpad1, true, false, ms(1));
        n.event(KeyCode::Digit1, true, true, ms(2));
        assert_eq!(n.digits, "01");
        for _ in 0..40 {
            n.event(KeyCode::Digit9, true, false, ms(2));
        }
        n.tick(ms(1352));
        assert_eq!(n.pick.unwrap().resolve(33, true), Some(Selection::Slot(32)));
    }

    fn input_app() -> App {
        let mut app = App::new();
        app.init_resource::<NumberEntry>()
            .init_resource::<Time<Real>>()
            .add_message::<KeyboardInput>()
            .add_message::<KeyboardFocusLost>()
            .add_systems(Update, read);
        app
    }

    fn key(app: &mut App, key_code: KeyCode, state: ButtonState) {
        app.world_mut().write_message(KeyboardInput {
            key_code,
            state,
            logical_key: bevy::input::keyboard::Key::Control,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
    }

    #[test]
    fn bank_prefixes_are_ordered_and_cancel_when_the_view_changes() {
        let mut app = input_app();
        app.insert_resource(Bank {
            slots: (0..15)
                .map(|i| crate::bank::Slot {
                    name: format!("Pose {i}"),
                    asset: default(),
                    clip: None,
                    clip_name: None,
                    undressed: None,
                })
                .collect(),
            inspection: None,
            current: Selection::Slot(0),
            requested: None,
            error: None,
        });
        key(&mut app, KeyCode::Digit1, ButtonState::Pressed);
        key(&mut app, KeyCode::Numpad2, ButtonState::Pressed);
        app.update();
        assert_eq!(
            app.world().resource::<NumberEntry>().pick,
            Some(Pick::Quick(12))
        );
        key(&mut app, KeyCode::Digit1, ButtonState::Pressed);
        app.update();
        let entry = app.world().resource::<NumberEntry>();
        assert_eq!(entry.pick, None);
        let hint = entry.hint(Some(app.world().resource::<Bank>())).unwrap();
        assert!(hint.contains("11 · Pose 11") && hint.contains("12 · Pose 12"));
        app.world_mut().write_message(KeyboardFocusLost);
        app.update();
        assert!(app.world().resource::<NumberEntry>().pending.is_none());
        key(&mut app, KeyCode::Digit1, ButtonState::Pressed);
        app.update();
        app.world_mut().resource_mut::<Bank>().requested = Some(Selection::Slot(6));
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(ms(350));
        app.update();
        assert_eq!(app.world().resource::<NumberEntry>().pick, None);
    }

    #[test]
    fn keyboard_messages_select_extended_slots_in_input_order() {
        let mut app = input_app();
        key(&mut app, KeyCode::ControlLeft, ButtonState::Pressed);
        key(&mut app, KeyCode::Digit1, ButtonState::Pressed);
        app.update();
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(ms(1200));
        key(&mut app, KeyCode::Numpad2, ButtonState::Pressed);
        key(&mut app, KeyCode::ControlLeft, ButtonState::Released);
        app.update();
        assert_eq!(app.world().resource::<NumberEntry>().digits, "12");
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(ms(1349));
        app.update();
        assert_eq!(app.world().resource::<NumberEntry>().pick, None);
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(ms(1));
        app.update();
        assert_eq!(
            app.world().resource::<NumberEntry>().pick,
            Some(Pick::Typed(12))
        );
    }
}
