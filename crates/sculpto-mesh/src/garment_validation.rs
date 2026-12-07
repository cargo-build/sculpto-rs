//! Sampled garment topology and contact checks in the posed GLB's metre frame.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::check::{ContactSurface, TriangleContact};
use crate::topology;

const SEAM_LIMIT_M: f64 = 0.000_010;
type Face = [u32; 3];
type Edge = [u32; 2];
pub type Point = [f64; 3];

/// One indexed stream. The client sends these triangles once, before Rest.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexedSurface {
    pub vertices: usize,
    pub triangles: Vec<Face>,
}

/// Version 1 of the index header sent by `sculpto garment validate-batch`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchTopology {
    pub version: u32,
    pub first_failure: bool,
    pub skin: IndexedSurface,
    pub cover: IndexedSurface,
    pub layers: Vec<Layer>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    name: String,
    triangles: Vec<u32>,
    openings: Vec<Opening>,
    seams: Vec<Seam>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Opening {
    name: String,
    vertices: Vec<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seam {
    name: String,
    pairs: Vec<Edge>,
}

/// One witness in the input index streams. Body crossings block publication.
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Finding {
    UnexpectedBoundary {
        layer: String,
        edge: Edge,
        triangles: Vec<u32>,
    },
    NonManifoldEdge {
        layer: String,
        edge: Edge,
        triangles: Vec<u32>,
    },
    OpeningChanged {
        layer: String,
        opening: String,
        edge: Edge,
        triangles: Vec<u32>,
    },
    CollapsedFace {
        layer: String,
        triangle: u32,
    },
    SplitSeam {
        layer: String,
        seam: Option<String>,
        vertices: Edge,
        distance_m: f64,
    },
    BodyContact {
        layer: String,
        contact: TriangleContact,
        garment_triangle: u32,
        skin_triangle: usize,
    },
    SelfContact {
        layer: String,
        contact: TriangleContact,
        garment_triangles: [u32; 2],
    },
}

impl Finding {
    pub fn blocks(&self) -> bool {
        match self {
            Self::BodyContact { contact, .. } => *contact == TriangleContact::Crossing,
            _ => true,
        }
    }
}

#[derive(Default, Serialize)]
pub struct SampleReport {
    pub blocking: usize,
    pub findings: Vec<Finding>,
}

impl SampleReport {
    fn record(&mut self, finding: Finding, first_failure: bool) -> bool {
        let blocks = finding.blocks();
        self.blocking += usize::from(blocks);
        self.findings.push(finding);
        first_failure && blocks
    }
}

struct PreparedLayer {
    name: String,
    ids: Vec<u32>,
    faces: Vec<Face>,
    welded_faces: Vec<Face>,
    openings: BTreeMap<Edge, String>,
    incidence: BTreeMap<Edge, Vec<u32>>,
    collapsed: Vec<u32>,
    stitches: Vec<(Edge, Option<String>)>,
}

fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}

fn edges(vertices: &[u32]) -> impl Iterator<Item = Edge> + '_ {
    vertices
        .iter()
        .zip(vertices.iter().cycle().skip(1))
        .map(|(&a, &b)| edge(a, b))
}

fn find(parents: &mut [u32], vertex: u32) -> u32 {
    let mut root = vertex;
    while parents[root as usize] != root {
        root = parents[root as usize];
    }
    let mut current = vertex;
    while parents[current as usize] != root {
        let parent = parents[current as usize];
        parents[current as usize] = root;
        current = parent;
    }
    root
}

fn join(parents: &mut [u32], [a, b]: Edge) {
    let [low, high] = edge(find(parents, a), find(parents, b));
    parents[high as usize] = low;
}

impl BatchTopology {
    /// Reject incomplete partitions, empty surfaces and out-of-range indices.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err("unsupported garment validation stream version".into());
        }
        for (name, surface) in [("skin", &self.skin), ("cover", &self.cover)] {
            if surface.vertices == 0
                || u32::try_from(surface.vertices).is_err()
                || surface.triangles.is_empty()
                || surface
                    .triangles
                    .iter()
                    .flatten()
                    .any(|&v| v as usize >= surface.vertices)
            {
                return Err(format!("invalid {name} triangle stream"));
            }
        }
        let mut names = BTreeSet::new();
        let mut assigned = vec![false; self.cover.triangles.len()];
        for layer in &self.layers {
            if layer.name.trim().is_empty()
                || !names.insert(&layer.name)
                || layer.triangles.is_empty()
            {
                return Err(format!(
                    "expected a unique, populated layer, got {:?}",
                    layer.name
                ));
            }
            for &tri in &layer.triangles {
                match assigned.get_mut(tri as usize) {
                    Some(seen) if !*seen => *seen = true,
                    _ => return Err(format!("invalid or repeated garment triangle {tri}")),
                }
            }
        }
        if assigned.contains(&false) {
            return Err("garment layers must assign every cover triangle".into());
        }
        Ok(())
    }
}

impl PreparedLayer {
    fn new(layer: Layer, faces: &[Face], rest: &[Point]) -> Result<Self, String> {
        let layer_faces: Vec<_> = layer
            .triangles
            .iter()
            .map(|&tri| faces[tri as usize])
            .collect();
        let vertices: BTreeSet<_> = layer_faces.iter().flatten().copied().collect();
        let mut parents: Vec<_> = (0..rest.len() as u32).collect();
        let mut coincident = HashMap::<_, Vec<u32>>::new();
        for &vertex in &vertices {
            coincident
                .entry(topology::key(rest[vertex as usize].map(|x| x as f32)))
                .or_default()
                .push(vertex);
        }
        let mut stitches = BTreeMap::new();
        for group in coincident.values() {
            for (i, &a) in group.iter().enumerate() {
                for &b in &group[i + 1..] {
                    stitches.insert(edge(a, b), None);
                }
            }
        }
        let mut seam_names = BTreeSet::new();
        let mut named_pairs = BTreeSet::new();
        for seam in layer.seams {
            if seam.name.trim().is_empty()
                || !seam_names.insert(seam.name.clone())
                || seam.pairs.is_empty()
            {
                return Err(format!("{}: invalid seam {:?}", layer.name, seam.name));
            }
            for [a, b] in seam.pairs {
                let pair = edge(a, b);
                if a == b
                    || !vertices.contains(&a)
                    || !vertices.contains(&b)
                    || !named_pairs.insert(pair)
                {
                    return Err(format!(
                        "{}: seam {:?} has invalid pair {pair:?}",
                        layer.name, seam.name
                    ));
                }
                stitches.insert(pair, Some(seam.name.clone()));
            }
        }
        for &pair in stitches.keys() {
            join(&mut parents, pair);
        }
        let welded_faces: Vec<_> = layer_faces
            .iter()
            .map(|face| face.map(|vertex| find(&mut parents, vertex)))
            .collect();
        let (incidence, collapsed) = Self::incidence(&layer.triangles, &welded_faces);
        let openings = Self::openings(&layer.name, layer.openings, &vertices, &mut parents)?;
        Ok(Self {
            name: layer.name,
            ids: layer.triangles,
            faces: layer_faces,
            welded_faces,
            openings,
            incidence,
            collapsed,
            stitches: stitches.into_iter().collect(),
        })
    }

    fn incidence(ids: &[u32], faces: &[Face]) -> (BTreeMap<Edge, Vec<u32>>, Vec<u32>) {
        let mut incidence = BTreeMap::<_, Vec<_>>::new();
        let mut collapsed = Vec::new();
        for (&id, vertices) in ids.iter().zip(faces) {
            if edges(vertices).any(|[a, b]| a == b) {
                collapsed.push(id);
                continue;
            }
            for edge in edges(vertices) {
                incidence.entry(edge).or_default().push(id);
            }
        }
        (incidence, collapsed)
    }

    fn openings(
        layer: &str,
        declarations: Vec<Opening>,
        vertices: &BTreeSet<u32>,
        parents: &mut [u32],
    ) -> Result<BTreeMap<Edge, String>, String> {
        let mut openings = BTreeMap::new();
        let mut names = BTreeSet::new();
        let mut rims = BTreeSet::new();
        for opening in declarations {
            if opening.name.trim().is_empty()
                || !names.insert(opening.name.clone())
                || opening.vertices.len() < 3
                || opening.vertices.iter().any(|v| !vertices.contains(v))
            {
                return Err(format!("{layer}: invalid opening {:?}", opening.name));
            }
            let rim: Vec<_> = opening.vertices.iter().map(|&v| find(parents, v)).collect();
            if rim.iter().any(|&v| !rims.insert(v)) {
                return Err(format!(
                    "{layer}: opening {:?} repeats a welded vertex",
                    opening.name
                ));
            }
            openings.extend(edges(&rim).map(|edge| (edge, opening.name.clone())));
        }
        Ok(openings)
    }

    fn rest_findings(&self) -> impl Iterator<Item = Finding> + '_ {
        let collapsed = self
            .collapsed
            .iter()
            .map(|&triangle| Finding::CollapsedFace {
                layer: self.name.clone(),
                triangle,
            });
        let edges = self.incidence.iter().filter_map(|(&edge, faces)| {
            if faces.len() > 2 {
                Some(Finding::NonManifoldEdge {
                    layer: self.name.clone(),
                    edge,
                    triangles: faces.clone(),
                })
            } else if faces.len() == 1 && !self.openings.contains_key(&edge) {
                Some(Finding::UnexpectedBoundary {
                    layer: self.name.clone(),
                    edge,
                    triangles: faces.clone(),
                })
            } else {
                None
            }
        });
        let rims = self.openings.iter().filter_map(|(&edge, opening)| {
            let triangles = self.incidence.get(&edge).map_or(&[][..], Vec::as_slice);
            (triangles.len() != 1).then(|| Finding::OpeningChanged {
                layer: self.name.clone(),
                opening: opening.clone(),
                edge,
                triangles: triangles.to_vec(),
            })
        });
        collapsed.chain(edges).chain(rims)
    }

    fn gaps<'a>(&'a self, cover: &'a [Point]) -> impl Iterator<Item = Finding> + 'a {
        self.stitches
            .iter()
            .filter_map(|&(vertices @ [a, b], ref seam)| {
                let [x, y, z] =
                    std::array::from_fn(|i| cover[a as usize][i] - cover[b as usize][i]);
                let distance_m = x.hypot(y).hypot(z);
                (distance_m > SEAM_LIMIT_M).then(|| Finding::SplitSeam {
                    layer: self.name.clone(),
                    seam: seam.clone(),
                    vertices,
                    distance_m,
                })
            })
    }
}

/// Reusable layer incidence for one motion, pinned to welded Rest vertices.
pub struct BatchValidator {
    skin: IndexedSurface,
    welded_skin: Vec<Face>,
    cover_vertices: usize,
    first_failure: bool,
    layers: Vec<PreparedLayer>,
}

fn finite(positions: &[Point], count: usize) -> bool {
    positions.len() == count && positions.iter().flatten().all(|&x| (x as f32).is_finite())
}

fn positions_f32(points: &[Point]) -> Vec<[f32; 3]> {
    points.iter().map(|p| p.map(|x| x as f32)).collect()
}

impl BatchValidator {
    pub fn new(
        topology: BatchTopology,
        skin_rest: &[Point],
        cover_rest: &[Point],
    ) -> Result<Self, String> {
        topology.validate()?;
        if !finite(skin_rest, topology.skin.vertices)
            || !finite(cover_rest, topology.cover.vertices)
        {
            return Err("invalid posed skin or cover coordinates".into());
        }
        let welded_skin =
            topology::position_topology(&positions_f32(skin_rest), &topology.skin.triangles)
                .triangles;
        let layers = topology
            .layers
            .into_iter()
            .map(|layer| PreparedLayer::new(layer, &topology.cover.triangles, cover_rest))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            skin: topology.skin,
            welded_skin,
            cover_vertices: topology.cover.vertices,
            first_failure: topology.first_failure,
            layers,
        })
    }

    /// Check the original coordinates. Welding never edits a render vertex or a face.
    pub fn sample(
        &self,
        skin: &[Point],
        cover: &[Point],
        rest: bool,
    ) -> Result<SampleReport, String> {
        if !finite(skin, self.skin.vertices) || !finite(cover, self.cover_vertices) {
            return Err("invalid posed skin or cover coordinates".into());
        }
        let mut report = SampleReport::default();
        for layer in &self.layers {
            if rest
                && layer
                    .rest_findings()
                    .any(|finding| report.record(finding, self.first_failure))
            {
                return Ok(report);
            }
            if layer
                .gaps(cover)
                .any(|finding| report.record(finding, self.first_failure))
            {
                return Ok(report);
            }
        }
        let skin_surface = ContactSurface::new(
            &positions_f32(skin),
            &self.skin.triangles,
            &self.welded_skin,
        );
        let cover = positions_f32(cover);
        for layer in &self.layers {
            let surface = ContactSurface::new(&cover, &layer.faces, &layer.welded_faces);
            if surface.pairs(&skin_surface, false, |cloth, skin_triangle, contact| {
                report.record(
                    Finding::BodyContact {
                        layer: layer.name.clone(),
                        contact,
                        garment_triangle: layer.ids[cloth],
                        skin_triangle,
                    },
                    self.first_failure,
                )
            }) || surface.pairs(&surface, true, |left, right, contact| {
                report.record(
                    Finding::SelfContact {
                        layer: layer.name.clone(),
                        contact,
                        garment_triangles: [layer.ids[left], layer.ids[right]],
                    },
                    self.first_failure,
                )
            }) {
                break;
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_limit_is_ten_micrometres_and_rest_detects_non_manifold_incidence() {
        let mut points = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
        ];
        let layer = PreparedLayer::new(
            Layer {
                name: "outer".into(),
                triangles: vec![0, 1, 2],
                openings: vec![],
                seams: vec![],
            },
            &[[0, 1, 2], [1, 3, 4], [3, 1, 5]],
            &points,
        )
        .unwrap();
        assert!(layer.rest_findings().any(|item| matches!(item,
            Finding::NonManifoldEdge { edge: [0, 1], triangles, .. } if triangles == [0, 1, 2])));
        points[3][0] = SEAM_LIMIT_M;
        assert_eq!(layer.gaps(&points).count(), 0);
        points[3][0] *= 1.01;
        assert!(matches!(
            layer.gaps(&points).next(),
            Some(Finding::SplitSeam {
                vertices: [0, 3],
                ..
            })
        ));
    }
}
