//! Laboratory (ADR 0092): the bits that the math functions of the C library give for the inputs the engine feeds them, so that two builds of the same
//! code (for musl and for glibc) can be compared. `libm-diff DIR` writes one file of little-endian result bits for each function into DIR, and prints
//! the number of inputs and a hash of each file. The functions are those the engine calls: `exp` on f32 (the SiLU of the experts) and on f64 (the softmax
//! of the router and of the attention), `powf` and `sin_cos` (the rotary embedding of the query and the key).
use std::io::Write;

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn main() -> std::io::Result<()> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("libm-diff DIR"));
    std::fs::create_dir_all(&dir)?;
    // The activations of a SiLU: exp(-v) for v over the range an expert's gate takes.
    let silu: Vec<u32> = (0..200_000)
        .map(|i| (-(-12. + 24. * i as f32 / 200_000.)).exp().to_bits())
        .collect();
    // The softmax of the router and of the attention: exp(score - max) with the difference in [-40, 0].
    let softmax: Vec<u64> = (0..200_000)
        .map(|i| (-40. * i as f64 / 200_000.).exp().to_bits())
        .collect();
    // The frequencies of the rotary embedding for a head of 128 values: theta ^ (-2i / 128), and the angles position * frequency.
    let theta = 10_000_f32;
    let frequencies: Vec<f32> = (0..64)
        .map(|i| theta.powf(-((2 * i) as f32) / 128_f32))
        .collect();
    let powers: Vec<u32> = frequencies.iter().map(|f| f.to_bits()).collect();
    let mut sines = Vec::new();
    let mut cosines = Vec::new();
    let mut angles = Vec::new();
    for position in 0..512 {
        for frequency in &frequencies {
            let angle = position as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            angles.push(angle.to_bits());
            sines.push(sin.to_bits());
            cosines.push(cos.to_bits());
        }
    }
    let write32 = |name: &str, values: &[u32]| -> std::io::Result<()> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::File::create(dir.join(name))?.write_all(&bytes)?;
        println!("{name}: {} values, hash {:016x}", values.len(), fnv(&bytes));
        Ok(())
    };
    // The same functions from the `libm` crate (the C library's math in Rust, the same on every system), to see whether it gives the bits of musl or of glibc.
    let crate_silu: Vec<u32> = (0..200_000)
        .map(|i| libm::expf(-(-12. + 24. * i as f32 / 200_000.)).to_bits())
        .collect();
    let crate_softmax: Vec<u64> = (0..200_000)
        .map(|i| libm::exp(-40. * i as f64 / 200_000.).to_bits())
        .collect();
    let crate_powers: Vec<u32> = (0..64)
        .map(|i| libm::powf(theta, -((2 * i) as f32) / 128_f32).to_bits())
        .collect();
    let (mut crate_sines, mut crate_cosines) = (Vec::new(), Vec::new());
    for position in 0..512 {
        for frequency in &frequencies {
            let (sin, cos) = libm::sincosf(position as f32 * frequency);
            crate_sines.push(sin.to_bits());
            crate_cosines.push(cos.to_bits());
        }
    }
    write32("exp_f32_crate", &crate_silu)?;
    write32("powf_crate", &crate_powers)?;
    write32("sin_crate", &crate_sines)?;
    write32("cos_crate", &crate_cosines)?;
    let bytes: Vec<u8> = crate_softmax.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::File::create(dir.join("exp_f64_crate"))?.write_all(&bytes)?;
    println!(
        "exp_f64_crate: {} values, hash {:016x}",
        crate_softmax.len(),
        fnv(&bytes)
    );
    write32("exp_f32", &silu)?;
    write32("powf", &powers)?;
    write32("angle", &angles)?;
    write32("sin", &sines)?;
    write32("cos", &cosines)?;
    let bytes: Vec<u8> = softmax.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::File::create(dir.join("exp_f64"))?.write_all(&bytes)?;
    println!(
        "exp_f64: {} values, hash {:016x}",
        softmax.len(),
        fnv(&bytes)
    );
    Ok(())
}
