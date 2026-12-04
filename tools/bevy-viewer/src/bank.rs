//! Explicit rest/clip slots for comparing poses without rebaking them in the viewer.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bevy::prelude::Resource;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    slots: Vec<SlotSpec>,
    inspection: Option<SlotSpec>,
}

/// One selectable view: a slot's dressed asset, the undressed half of a paired
/// slot, or the inspection asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Slot(usize),
    Undressed(usize),
    Inspection,
}
impl Selection {
    /// The bank slot a view belongs to; the inspection asset has none.
    pub fn index(self) -> Option<usize> {
        match self {
            Self::Slot(index) | Self::Undressed(index) => Some(index),
            Self::Inspection => None,
        }
    }
    /// The wire form: the slot index or `"inspection"`. The half of the pair is
    /// reported apart, under `wardrobe`.
    pub fn value(self) -> Value {
        match self.index() {
            Some(index) => json!(index),
            None => json!("inspection"),
        }
    }
    /// The selection in an error message: `2`, `undressed 2` or `inspection`.
    pub fn describe(self) -> String {
        match self {
            Self::Slot(index) => index.to_string(),
            Self::Undressed(index) => format!("undressed {index}"),
            Self::Inspection => "inspection".into(),
        }
    }
}

/// Which half of a paired slot a view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dress {
    Dressed,
    Undressed,
}
impl Dress {
    pub fn opposite(self) -> Self {
        match self {
            Self::Dressed => Self::Undressed,
            Self::Undressed => Self::Dressed,
        }
    }
    /// The wire form of the mode: `true` for the undressed half.
    pub fn undressed(self) -> bool {
        self == Self::Undressed
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SlotSpec {
    name: String,
    asset: PathBuf,
    clip: Option<String>,
    /// The same figure without its garments. It carries the slot's clip under the same name.
    undressed: Option<PathBuf>,
}

/// The undressed half of a paired slot.
#[derive(Debug)]
pub struct Undressed {
    pub asset: PathBuf,
    /// The slot's clip, at its index inside the undressed GLB.
    pub clip: Option<usize>,
}

#[derive(Debug)]
pub struct Slot {
    pub name: String,
    pub asset: PathBuf,
    pub clip: Option<usize>,
    pub clip_name: Option<String>,
    /// Present for a paired slot: `U` swaps between the two assets.
    pub undressed: Option<Undressed>,
}

#[derive(Resource, Debug)]
pub struct Bank {
    pub slots: Vec<Slot>,
    pub inspection: Option<Slot>,
    pub current: Selection,
    pub requested: Option<Selection>,
    pub error: Option<String>,
}

/// The file a selection stages and the clip that file must still carry there.
pub struct View<'a> {
    pub name: &'a str,
    pub asset: &'a Path,
    pub clip: Option<usize>,
    pub clip_name: Option<&'a str>,
}

/// One asset of a bank entry: its canonical path and the animation names the
/// file carries, read once per distinct path.
fn asset_clips<'a>(
    parent: &Path,
    requested: &Path,
    clips: &'a mut HashMap<PathBuf, Vec<String>>,
) -> Result<(&'a Path, &'a [String]), String> {
    let asset = parent
        .join(requested)
        .canonicalize()
        .map_err(|error| format!("{}: {error}", requested.display()))?;
    if asset.extension().is_none_or(|extension| extension != "glb") {
        return Err(format!("{}: bank assets must be GLB", asset.display()));
    }
    if !clips.contains_key(&asset) {
        let bytes = std::fs::read(&asset).map_err(|error| error.to_string())?;
        let names = crate::glb_animation_names_bytes(&bytes)
            .ok_or_else(|| format!("{}: invalid GLB metadata", asset.display()))?;
        clips.insert(asset.clone(), names);
    }
    let (path, names) = clips
        .get_key_value(&asset)
        .expect("the clip names were just inserted");
    Ok((path, names))
}

/// Resolve one bank entry against the manifest's directory. Both halves of a
/// paired entry play the same clip name, each at its own index in its own file.
fn load_slot(
    parent: &Path,
    clips: &mut HashMap<PathBuf, Vec<String>>,
    spec: SlotSpec,
) -> Result<Slot, String> {
    if spec.name.trim().is_empty() {
        return Err("bank slot name must not be empty".into());
    }
    let (asset, names) = asset_clips(parent, &spec.asset, clips)?;
    let clip = resolve_clip(names, spec.clip.as_deref())?;
    let asset = asset.to_path_buf();
    let undressed = spec
        .undressed
        .map(|requested| -> Result<Undressed, String> {
            let (asset, names) = asset_clips(parent, &requested, clips)?;
            let clip = resolve_clip(names, spec.clip.as_deref())
                .map_err(|error| format!("{}: {error}", asset.display()))?;
            Ok(Undressed {
                asset: asset.to_path_buf(),
                clip,
            })
        })
        .transpose()?;
    Ok(Slot {
        name: spec.name,
        asset,
        clip,
        clip_name: spec.clip,
        undressed,
    })
}

impl Bank {
    /// Validate every entry before replacing a live actor; missing clips never fall back.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let manifest: Manifest =
            serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        if manifest.version != 1 || manifest.slots.is_empty() {
            return Err("bank requires version 1 and at least one slot".into());
        }
        let parent = path.parent().ok_or("bank path has no parent")?;
        if manifest
            .inspection
            .as_ref()
            .is_some_and(|s| s.clip.is_some())
        {
            return Err("Ctrl+0 inspection must be a rest asset".into());
        }
        if manifest
            .inspection
            .as_ref()
            .is_some_and(|s| s.undressed.is_some())
        {
            return Err("Ctrl+0 inspection is one asset; drop \"undressed\"".into());
        }
        let mut clips = HashMap::new();
        let inspection = manifest
            .inspection
            .map(|spec| load_slot(parent, &mut clips, spec))
            .transpose()?;
        let slots = manifest
            .slots
            .into_iter()
            .map(|spec| load_slot(parent, &mut clips, spec))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            slots,
            inspection,
            current: Selection::Slot(0),
            requested: None,
            error: None,
        })
    }

    pub fn slot(&self, i: Selection) -> Option<&Slot> {
        match i {
            Selection::Slot(n) => self.slots.get(n),
            Selection::Undressed(n) => self.slots.get(n).filter(|slot| slot.undressed.is_some()),
            Selection::Inspection => self.inspection.as_ref(),
        }
    }

    /// The file a selection stages and the clip that file must still carry.
    pub fn view(&self, i: Selection) -> Option<View<'_>> {
        let slot = self.slot(i)?;
        let undressed = match i {
            Selection::Undressed(_) => slot.undressed.as_ref(),
            _ => None,
        };
        Some(View {
            name: &slot.name,
            asset: undressed.map_or(&slot.asset, |half| &half.asset),
            clip: undressed.map_or(slot.clip, |half| half.clip),
            clip_name: slot.clip_name.as_deref(),
        })
    }

    /// The half of a pair a selection shows; `None` for an unpaired slot or the inspection asset.
    pub fn dress(&self, i: Selection) -> Option<Dress> {
        match i {
            Selection::Undressed(_) if self.slot(i).is_some() => Some(Dress::Undressed),
            Selection::Slot(_) if self.slot(i).is_some_and(|slot| slot.undressed.is_some()) => {
                Some(Dress::Dressed)
            }
            _ => None,
        }
    }

    /// The selection the viewer is committed to: the one still loading, else the one on screen.
    pub fn committed(&self) -> Selection {
        self.requested.unwrap_or(self.current)
    }

    /// The selection that shows `undressed` of the committed slot, or the reason there is none.
    pub fn wardrobe_target(&self, undressed: bool) -> Result<Selection, String> {
        let Some(index) = self.committed().index() else {
            return Err(
                "the inspection asset (Ctrl+0) has no undressed half; select a slot first".into(),
            );
        };
        let dress = match undressed {
            true => Dress::Undressed,
            false => Dress::Dressed,
        };
        match (
            dress,
            self.slots
                .get(index)
                .filter(|slot| slot.undressed.is_some()),
        ) {
            (_, None) => Err(format!("bank slot {index} has no undressed asset")),
            (Dress::Undressed, Some(_)) => Ok(Selection::Undressed(index)),
            (Dress::Dressed, Some(_)) => Ok(Selection::Slot(index)),
        }
    }

    /// The selection that shows the other half of the committed slot; `None` when there is none.
    pub fn wardrobe_toggle(&self) -> Option<Selection> {
        let undressed = match self.dress(self.committed())? {
            Dress::Dressed => true,
            Dress::Undressed => false,
        };
        self.wardrobe_target(undressed).ok()
    }

    /// Whether any slot is paired, so the controls card has a wardrobe to explain.
    pub fn has_wardrobe(&self) -> bool {
        self.slots.iter().any(|slot| slot.undressed.is_some())
    }

    pub fn caption(&self, i: Selection) -> String {
        let view = self.view(i).expect("only admitted slots receive captions");
        let dress = match self.dress(i) {
            Some(Dress::Undressed) => " · undressed",
            _ => "",
        };
        match i {
            Selection::Slot(index) | Selection::Undressed(index) => {
                format!("{index} · {}{dress}", view.name)
            }
            Selection::Inspection => format!("Ctrl+0 · {}", view.name),
        }
    }

    pub fn state(&self) -> Value {
        let wardrobe = self.dress(self.current).map(|dress| {
            json!({
                "undressed": dress.undressed(),
                "requested": self.requested
                    .filter(|requested| requested.index() == self.current.index())
                    .and_then(|requested| self.dress(requested))
                    .map(Dress::undressed),
            })
        });
        json!({
            "current": self.current.value(),
            "requested": self.requested.map(Selection::value),
            "error": self.error,
            "wardrobe": wardrobe,
            "inspection":self.inspection.as_ref().map(|s|json!({"key":"Ctrl+0","name":s.name,"asset":s.asset})),
            "slots": self.slots.iter().enumerate().map(|(index, slot)| json!({
                "index": index, "name": slot.name, "asset": slot.asset,
                "clip": slot.clip,
                "undressed": slot.undressed.as_ref().map(|half| &half.asset),
            })).collect::<Vec<_>>(),
        })
    }
}

fn resolve_clip(names: &[String], requested: Option<&str>) -> Result<Option<usize>, String> {
    let Some(name) = requested else {
        return Ok(None);
    };
    let matches: Vec<usize> = names
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| (candidate == name).then_some(index))
        .collect();
    match matches.as_slice() {
        [index] => Ok(Some(*index)),
        [] => Err(format!(
            "bank clip {name:?} is absent; available: {names:?}"
        )),
        _ => Err(format!("bank clip {name:?} is ambiguous")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sculpto-bank-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp bank dir");
        dir
    }

    /// A GLB that names its animations and carries nothing else: the bank reads only its JSON chunk.
    fn glb(names: &[&str]) -> Vec<u8> {
        let animations: Vec<Value> = names.iter().map(|name| json!({"name": name})).collect();
        let json = json!({ "animations": animations }).to_string();
        let padding = (4 - json.len() % 4) % 4;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"glTF");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&((12 + 8 + json.len() + padding) as u32).to_le_bytes());
        bytes.extend_from_slice(&((json.len() + padding) as u32).to_le_bytes());
        bytes.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        bytes.extend_from_slice(json.as_bytes());
        bytes.extend(std::iter::repeat_n(b' ', padding));
        bytes
    }

    fn write_bank(dir: &Path, slots: Value, inspection: Value) -> PathBuf {
        let path = dir.join("bank.json");
        std::fs::write(
            &path,
            json!({"version": 1, "slots": slots, "inspection": inspection}).to_string(),
        )
        .expect("bank manifest");
        path
    }

    fn fixture_bank(paired: bool) -> Bank {
        let undressed = paired.then(|| Undressed {
            asset: PathBuf::from("/bank/body.glb"),
            clip: Some(1),
        });
        Bank {
            slots: vec![
                Slot {
                    name: "Outfit".into(),
                    asset: PathBuf::from("/bank/outfit.glb"),
                    clip: Some(2),
                    clip_name: Some("Run".into()),
                    undressed,
                },
                Slot {
                    name: "Plain".into(),
                    asset: PathBuf::from("/bank/plain.glb"),
                    clip: None,
                    clip_name: None,
                    undressed: None,
                },
            ],
            inspection: Some(Slot {
                name: "Cut".into(),
                asset: PathBuf::from("/bank/cut.glb"),
                clip: None,
                clip_name: None,
                undressed: None,
            }),
            current: Selection::Slot(0),
            requested: None,
            error: None,
        }
    }

    #[test]
    fn rest_and_named_clips_are_distinct_and_missing_names_do_not_fall_back() {
        let names = vec!["Rest".into(), "Walk".into(), "Run".into()];
        assert_eq!(resolve_clip(&names, None).unwrap(), None);
        assert_eq!(resolve_clip(&names, Some("Run")).unwrap(), Some(2));
        assert!(resolve_clip(&names, Some("Wlak")).is_err());
        assert!(resolve_clip(&["Walk".into(), "Walk".into()], Some("Walk")).is_err());
    }

    #[test]
    fn thirty_three_slots_coexist_with_a_separate_inspection() {
        let dir = temp_dir("large");
        let path = dir.join("bank.json");
        let asset = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/synthetic.glb");
        let slots = (0..33)
            .map(|i| json!({"name": format!("Pose {i}"), "asset": asset, "clip":null}))
            .collect::<Vec<_>>();
        let inspection = json!({"name":"Cut", "asset":asset, "clip":null});
        std::fs::write(
            &path,
            json!({"version":1,"slots":slots,"inspection":inspection}).to_string(),
        )
        .unwrap();
        let loaded = Bank::load(&path);
        std::fs::remove_dir_all(dir).unwrap();
        let bank = loaded.unwrap();
        assert_eq!(bank.slots.len(), 33);
        for i in [0, 10, 12, 32] {
            assert_eq!(
                bank.slot(Selection::Slot(i)).unwrap().name,
                format!("Pose {i}")
            );
        }
        assert_eq!(bank.slot(Selection::Inspection).unwrap().name, "Cut");
        assert!(bank.slot(Selection::Slot(33)).is_none());
    }

    #[test]
    fn a_paired_slot_plays_its_clip_by_name_in_each_file() {
        let dir = temp_dir("paired");
        std::fs::write(dir.join("outfit.glb"), glb(&["Idle", "Walk", "Run"])).unwrap();
        std::fs::write(dir.join("body.glb"), glb(&["Run", "Idle", "Walk"])).unwrap();
        let path = write_bank(
            &dir,
            json!([
                {"name": "Outfit", "asset": "outfit.glb", "clip": "Run", "undressed": "./body.glb"},
                {"name": "Rest", "asset": "outfit.glb", "clip": null, "undressed": "body.glb"},
                {"name": "Plain", "asset": "outfit.glb", "clip": "Walk"}
            ]),
            Value::Null,
        );
        let bank = Bank::load(&path).expect("a paired bank loads");
        let outfit = bank.slots[0].undressed.as_ref().expect("slot 0 is paired");
        assert_eq!(outfit.asset, dir.join("body.glb").canonicalize().unwrap());
        assert_eq!(outfit.clip, Some(0), "Run is animation 0 in the body file");
        assert_eq!(
            bank.slots[0].clip,
            Some(2),
            "and animation 2 in the outfit file"
        );
        assert_eq!(bank.slots[1].undressed.as_ref().unwrap().clip, None);
        assert!(bank.slots[2].undressed.is_none());
        assert!(bank.has_wardrobe());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_unpaired_inspection_or_a_file_without_the_clip_refuses_the_bank() {
        let dir = temp_dir("refusals");
        std::fs::write(dir.join("outfit.glb"), glb(&["Idle", "Run"])).unwrap();
        std::fs::write(dir.join("body.glb"), glb(&["Idle"])).unwrap();
        std::fs::write(dir.join("body.gltf"), glb(&["Idle", "Run"])).unwrap();
        let slots = |undressed: &str| json!([{"name": "Outfit", "asset": "outfit.glb", "clip": "Run", "undressed": undressed}]);
        let error = Bank::load(&write_bank(&dir, slots("body.glb"), Value::Null))
            .expect_err("the body carries no Run");
        assert!(
            error.contains("body.glb") && error.contains("Run") && error.contains("Idle"),
            "{error}"
        );
        let error =
            Bank::load(&write_bank(&dir, slots("body.gltf"), Value::Null)).expect_err("not a GLB");
        assert!(error.contains("bank assets must be GLB"), "{error}");
        let error = Bank::load(&write_bank(&dir, slots("missing.glb"), Value::Null))
            .expect_err("no such file");
        assert!(error.contains("missing.glb"), "{error}");
        let inspection =
            json!({"name": "Cut", "asset": "outfit.glb", "clip": null, "undressed": "body.glb"});
        let error = Bank::load(&write_bank(&dir, slots("body.gltf"), inspection))
            .expect_err("the inspection asset is not paired");
        assert!(error.contains("Ctrl+0"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wardrobe_requests_follow_the_committed_slot() {
        let mut bank = fixture_bank(true);
        assert_eq!(bank.wardrobe_toggle(), Some(Selection::Undressed(0)));
        assert_eq!(bank.wardrobe_target(true), Ok(Selection::Undressed(0)));
        assert_eq!(bank.wardrobe_target(false), Ok(Selection::Slot(0)));
        bank.requested = Some(Selection::Undressed(0));
        assert_eq!(
            bank.wardrobe_toggle(),
            Some(Selection::Slot(0)),
            "a second press turns back while the half loads"
        );
        bank.requested = Some(Selection::Slot(1));
        assert_eq!(
            bank.wardrobe_toggle(),
            None,
            "the slot on its way has no pair"
        );
        assert_eq!(
            bank.wardrobe_target(true),
            Err("bank slot 1 has no undressed asset".into())
        );
        bank.requested = None;
        bank.current = Selection::Undressed(0);
        assert_eq!(bank.wardrobe_toggle(), Some(Selection::Slot(0)));
        bank.current = Selection::Slot(1);
        assert_eq!(bank.wardrobe_toggle(), None);
        assert!(bank.slot(Selection::Undressed(1)).is_none());
        bank.current = Selection::Inspection;
        assert_eq!(bank.wardrobe_toggle(), None);
        assert!(bank.wardrobe_target(true).unwrap_err().contains("Ctrl+0"));
        assert!(!fixture_bank(false).has_wardrobe());
    }

    #[test]
    fn state_names_the_half_on_screen_and_the_file_of_each_pair() {
        let mut bank = fixture_bank(true);
        let state = bank.state();
        assert_eq!(state["current"], 0);
        assert_eq!(
            state["wardrobe"],
            json!({"undressed": false, "requested": null})
        );
        assert_eq!(state["slots"][0]["undressed"], "/bank/body.glb");
        assert!(state["slots"][1]["undressed"].is_null());
        bank.requested = Some(Selection::Undressed(0));
        assert_eq!(bank.state()["wardrobe"]["requested"], true);
        bank.current = Selection::Undressed(0);
        bank.requested = None;
        assert_eq!(
            bank.state()["wardrobe"],
            json!({"undressed": true, "requested": null})
        );
        assert_eq!(
            bank.state()["current"],
            0,
            "the slot index stays the wire form"
        );
        assert_eq!(
            bank.caption(Selection::Undressed(0)),
            "0 · Outfit · undressed"
        );
        assert_eq!(bank.caption(Selection::Slot(0)), "0 · Outfit");
        bank.requested = Some(Selection::Slot(1));
        assert!(
            bank.state()["wardrobe"]["requested"].is_null(),
            "another slot on its way is not this pair's request"
        );
        bank.current = Selection::Slot(1);
        bank.requested = None;
        assert!(bank.state()["wardrobe"].is_null());
    }
}
