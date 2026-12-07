//! Framing for indexed, sampled garment geometry on stdin.

use std::io::{self, BufRead, Write};

use sculpto_mesh::garment_validation::{BatchTopology, BatchValidator, Point};

pub(crate) fn batch(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("usage: sculpto garment validate-batch < indexed-pose-stream".into());
    }
    stream(io::stdin().lock(), io::stdout().lock())
}

fn stream(mut input: impl BufRead, mut output: impl Write) -> Result<(), String> {
    let mut header = String::new();
    input
        .read_line(&mut header)
        .map_err(|error| error.to_string())?;
    let topology: BatchTopology =
        serde_json::from_str(&header).map_err(|error| error.to_string())?;
    topology.validate()?;
    let skin_count = topology.skin.vertices;
    let cover_count = topology.cover.vertices;
    let first_failure = topology.first_failure;
    let frame_len = skin_count
        .checked_add(cover_count)
        .and_then(|count| count.checked_mul(24))
        .ok_or("garment pose frame is too large")?;
    let mut bytes = vec![0; frame_len];
    let rest = read_pose(&mut input, &mut bytes)?.ok_or("garment batch requires a Rest pose")?;
    let (skin, cover) = rest.split_at(skin_count);
    let validator = BatchValidator::new(topology, skin, cover)?;
    let report = validator.sample(skin, cover, true)?;
    emit(&mut output, &report)?;
    if first_failure && report.blocking != 0 {
        return Ok(());
    }
    while let Some(points) = read_pose(&mut input, &mut bytes)? {
        let (skin, cover) = points.split_at(skin_count);
        let report = validator.sample(skin, cover, false)?;
        emit(&mut output, &report)?;
        if first_failure && report.blocking != 0 {
            break;
        }
    }
    Ok(())
}

fn read_pose(input: &mut impl BufRead, bytes: &mut [u8]) -> Result<Option<Vec<Point>>, String> {
    if input
        .fill_buf()
        .map_err(|error| error.to_string())?
        .is_empty()
    {
        return Ok(None);
    }
    input
        .read_exact(bytes)
        .map_err(|error| format!("incomplete garment pose: {error}"))?;
    let points = bytes
        .as_chunks::<24>()
        .0
        .iter()
        .map(|point| {
            let (x, rest) = point.split_at(8);
            let (y, z) = rest.split_at(8);
            [x, y, z].map(|axis| {
                f64::from_le_bytes(axis.try_into().expect("a coordinate is eight bytes"))
            })
        })
        .collect();
    Ok(Some(points))
}

fn emit(
    out: &mut impl Write,
    report: &sculpto_mesh::garment_validation::SampleReport,
) -> Result<(), String> {
    serde_json::to_writer(&mut *out, report).map_err(|error| error.to_string())?;
    out.write_all(b"\n")
        .and_then(|()| out.flush())
        .map_err(|error| error.to_string())
}
