use super::*;
use safetensors::tensor::{TensorView, serialize};

fn bundle(dtype: Dtype, shape: Vec<usize>, data: &[u8]) -> Vec<u8> {
    serialize(
        [("matrix", TensorView::new(dtype, shape, data).unwrap())],
        None,
    )
    .unwrap()
}
fn load(bytes: Vec<u8>) -> Result<Checkpoint> {
    let hash = Sha256::digest(&bytes).into();
    Checkpoint::from_bytes(bytes, hash)
}
#[test]
fn normalization_vectors_validate_rank_precision_budget_and_finiteness() {
    for (dtype, raw) in [
        (
            Dtype::F32,
            [1_f32.to_le_bytes(), (-2_f32).to_le_bytes()].concat(),
        ),
        (Dtype::BF16, vec![0x80, 0x3f, 0, 0xc0]),
    ] {
        let checkpoint = load(bundle(dtype, vec![2], &raw)).unwrap();
        assert_eq!(checkpoint.vector("matrix", 8).unwrap(), vec![1., -2.]);
        assert!(checkpoint.vector("matrix", 7).is_err());
        assert!(checkpoint.vector("missing", 8).is_err());
        assert!(checkpoint.vector("", 8).is_err());
    }
    for bytes in [
        bundle(Dtype::F32, vec![1, 1], &[0; 4]),
        bundle(Dtype::F32, vec![0], &[]),
        bundle(Dtype::F16, vec![1], &[0; 2]),
        bundle(Dtype::BF16, vec![1], &[0x80, 0x7f]),
        bundle(Dtype::F32, vec![1], &f32::NAN.to_le_bytes()),
    ] {
        assert!(load(bytes).unwrap().vector("matrix", 1024).is_err());
    }
}
#[test]
fn f32_and_bf16_decode_exactly_and_obey_aggregate_budget() {
    for (dtype, raw) in [
        (
            Dtype::F32,
            [1_f32.to_le_bytes(), (-2_f32).to_le_bytes()].concat(),
        ),
        (Dtype::BF16, vec![0x80, 0x3f, 0, 0xc0]),
    ] {
        let checkpoint = load(bundle(dtype, vec![1, 2], &raw)).unwrap();
        let result = checkpoint.matrices(&["matrix"], 8).unwrap();
        assert_eq!(result[0].data(), &[1., -2.]);
        assert!(checkpoint.matrices(&["matrix"], 7).is_err());
        assert!(checkpoint.matrices(&["missing"], 1024).is_err());
        assert!(checkpoint.matrices(&["matrix", "matrix"], 1024).is_err());
        assert!(checkpoint.matrices(&[], 1024).is_err());
    }
    let raw = [0_u8; 4];
    let bytes = serialize(
        [
            ("a", TensorView::new(Dtype::F32, vec![1, 1], &raw).unwrap()),
            ("b", TensorView::new(Dtype::F32, vec![1, 1], &raw).unwrap()),
        ],
        None,
    )
    .unwrap();
    let checkpoint = load(bytes).unwrap();
    assert!(checkpoint.matrices(&["a", "b"], 7).is_err());
    assert_eq!(checkpoint.matrices(&["a", "b"], 8).unwrap().len(), 2);
}
#[test]
fn integrity_truncation_offsets_and_header_limits_are_checked() {
    let bytes = bundle(Dtype::F32, vec![1, 1], &[0; 4]);
    assert!(Checkpoint::from_bytes(bytes.clone(), [0; 32]).is_err());
    assert!(load(bytes[..bytes.len() - 1].to_vec()).is_err());
    assert!(load((MAX_HEADER as u64 + 1).to_le_bytes().to_vec()).is_err());
    let header = br#"{"a":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}"#;
    let invalid = [
        (header.len() as u64).to_le_bytes().to_vec(),
        header.to_vec(),
        vec![0; 4],
    ]
    .concat();
    assert!(load(invalid).is_err());
    assert!(load(vec![0; 7]).is_err());
}
#[test]
fn unsupported_shapes_types_and_nonfinite_values_are_rejected() {
    for bytes in [
        bundle(Dtype::F32, vec![1], &[0; 4]),
        bundle(Dtype::F32, vec![0, 1], &[]),
        bundle(Dtype::F16, vec![1, 1], &[0; 2]),
        bundle(Dtype::BF16, vec![1, 1], &[0x80, 0x7f]),
        bundle(Dtype::F32, vec![1, 1], &f32::NAN.to_le_bytes()),
    ] {
        assert!(load(bytes).unwrap().matrices(&["matrix"], 1024).is_err());
    }
}
#[test]
fn file_limit_is_applied_before_reading_or_decoding() {
    let path = std::env::temp_dir().join(format!(
        "mesh-model-{}-limit-test.safetensors",
        std::process::id()
    ));
    let bytes = bundle(Dtype::F32, vec![1, 1], &[0; 4]);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    std::io::Write::write_all(&mut file, &bytes).unwrap();
    drop(file);
    let hash = Sha256::digest(&bytes).into();
    let result = Checkpoint::open(&path, hash, bytes.len());
    let too_small = Checkpoint::open(&path, hash, bytes.len() - 1);
    let invalid_limit = Checkpoint::open(&path, hash, MAX_FILE + 1);
    std::fs::remove_file(path).unwrap();
    assert!(result.is_ok());
    assert!(too_small.is_err());
    assert!(invalid_limit.is_err());
}
