use super::*;
#[path = "../examples/support/legacy.rs"]
mod legacy;

#[test]
fn wire_compatibility_and_reused_buffer_capacity() {
    let mut frame = Vec::new();
    let messages = [
        Message::Execute {
            request_id: u64::MAX,
            peer_id: [1; 32],
            model_id: [2; 32],
            expert: 4095,
            input: vec![-0., 1., -2., f32::MIN_POSITIVE],
        },
        Message::Output {
            request_id: 2,
            output: vec![f32::MAX; MAX_ELEMENTS],
        },
        Message::BatchOutput {
            request_id: 3,
            output: vec![1.; MAX_ELEMENTS],
        },
        Message::ExecuteBatch {
            request_id: 4,
            peer_id: [3; 32],
            model_id: [4; 32],
            experts: vec![7, 2],
            input: vec![0.5; MAX_ELEMENTS / 2],
        },
        Message::Failure {
            request_id: 5,
            code: u32::MAX,
        },
        Message::Ping { request_id: 6 },
        Message::Pong { request_id: 7 },
        Message::Describe { request_id: 8 },
        Message::Advertise {
            request_id: 9,
            advertisement: Advertisement {
                peer_id: [5; 32],
                model_id: [6; 32],
                input_size: 32,
                hidden_size: 128,
                total_experts: 4096,
                top_k: 2,
                experts: (0..4096).collect(),
                memory_budget_bytes: None,
            },
        },
    ];
    for message in &messages {
        let old = legacy::encode(message).unwrap();
        encode_into(message, &mut frame).unwrap();
        assert_eq!(frame, old);
        assert_eq!(encode(message).unwrap(), old);
        assert_eq!(read_message(&mut frame.as_slice()).unwrap(), *message);
    }
    let pointer = frame.as_ptr();
    let capacity = frame.capacity();
    for message in messages.iter().rev() {
        encode_into(message, &mut frame).unwrap();
        assert_eq!(frame.as_ptr(), pointer);
        assert_eq!(frame.capacity(), capacity);
    }
}

/// The ids of a 48-layer model with 128 experts a layer are 6,144 flat ids (Qwen3-30B-A3B, ADR 0098): an owner of it advertises them, and a number past the bound is refused.
#[test]
fn an_advertisement_carries_the_expert_ids_of_a_large_layered_model() {
    let advertisement = |total: u32, experts: Vec<u32>| Advertisement {
        peer_id: [5; 32],
        model_id: [6; 32],
        input_size: 2048,
        hidden_size: 768,
        total_experts: total,
        top_k: 8,
        experts,
        memory_budget_bytes: None,
    };
    let held: Vec<u32> = (0..6144)
        .filter(|id| id % 16 == 0 || id % 16 == 15)
        .collect();
    let message = Message::Advertise {
        request_id: 1,
        advertisement: advertisement(6144, held),
    };
    let frame = encode(&message).unwrap();
    assert_eq!(read_message(&mut frame.as_slice()).unwrap(), message);
    let all = Message::Advertise {
        request_id: 2,
        advertisement: advertisement(MAX_EXPERTS as u32, (0..MAX_EXPERTS as u32).collect()),
    };
    assert!(encode(&all).unwrap().len() <= MAX_FRAME);
    assert_eq!(
        read_message(&mut encode(&all).unwrap().as_slice()).unwrap(),
        all
    );
    assert!(
        advertisement(MAX_EXPERTS as u32 + 1, vec![0])
            .validate()
            .is_err()
    );
}

#[test]
fn invalid_encode_is_empty_and_next_call_recovers() {
    let mut frame = vec![9; 1024];
    for values in [
        vec![],
        vec![f32::NAN],
        vec![f32::INFINITY],
        vec![0.; MAX_ELEMENTS + 1],
    ] {
        assert!(
            encode_into(
                &Message::Output {
                    request_id: 1,
                    output: values
                },
                &mut frame
            )
            .is_err()
        );
        assert!(frame.is_empty());
        encode_into(&Message::Ping { request_id: 2 }, &mut frame).unwrap();
        assert_eq!(
            frame,
            legacy::encode(&Message::Ping { request_id: 2 }).unwrap()
        );
    }
}

#[test]
fn buffered_reads_are_bounded_and_preserve_framing() {
    let message = Message::Output {
        request_id: 1,
        output: vec![1.; 1024],
    };
    let full = encode(&message).unwrap();
    let mut body = Vec::new();
    assert_eq!(
        read_next_message_buffered(&mut full.as_slice(), &mut body).unwrap(),
        Some(message)
    );
    let ptr = body.as_ptr();
    let capacity = body.capacity();
    for end in 1..full.len() {
        assert!(read_next_message_buffered(&mut &full[..end], &mut body).is_err());
        assert_eq!(body.as_ptr(), ptr);
        assert_eq!(body.capacity(), capacity);
    }
    let mut oversized = (u32::MAX).to_be_bytes().as_slice().to_vec();
    oversized.extend_from_slice(&[0; 15]);
    assert!(read_next_message_buffered(&mut oversized.as_slice(), &mut body).is_err());
    assert!(body.is_empty());
    assert_eq!(body.capacity(), capacity);
    let ping = Message::Ping { request_id: 2 };
    let bytes = encode(&ping).unwrap();
    let mut stream = [bytes.as_slice(), bytes.as_slice()].concat();
    let mut reader = stream.as_slice();
    for _ in 0..2 {
        assert_eq!(
            read_next_message_buffered(&mut reader, &mut body).unwrap(),
            Some(Message::Ping { request_id: 2 })
        );
    }
    assert!(
        read_next_message_buffered(&mut reader, &mut body)
            .unwrap()
            .is_none()
    );
    stream.clear();
    assert_eq!(body.capacity(), capacity);
}

#[test]
fn the_attention_request_and_its_end_round_trip_and_every_malformed_request_is_refused() {
    let request = Message::AttendTokens {
        request_id: 77,
        peer_id: [3; 32],
        model_id: [4; 32],
        session: u64::MAX - 5,
        layer: 47,
        start: 31,
        tokens: 5,
        input: (0..5 * 2048).map(|i| (i as f32) * 0.001 - 3.).collect(),
    };
    let frame = encode(&request).unwrap();
    assert_eq!(read_message(&mut frame.as_slice()).unwrap(), request);
    assert_eq!(request.request_id(), 77);
    // The widest request is 16 tokens of the hidden size of Qwen3-30B-A3B and is a frame.
    let widest = Message::AttendTokens {
        request_id: 1,
        peer_id: [3; 32],
        model_id: [4; 32],
        session: 1,
        layer: 0,
        start: 0,
        tokens: 16,
        input: vec![0.25; 16 * 2048],
    };
    let frame = encode(&widest).unwrap();
    assert!(frame.len() - 4 <= MAX_FRAME);
    assert_eq!(read_message(&mut frame.as_slice()).unwrap(), widest);
    // No tokens, too many, an input that is not a whole number of rows, an empty or a non-finite input.
    for (tokens, input) in [
        (0, vec![0.5; 4]),
        (17, vec![0.5; 17 * 4]),
        (3, vec![0.5; 10]),
        (1, vec![]),
        (2, vec![0.5, f32::NAN, 1., 2.]),
    ] {
        let message = Message::AttendTokens {
            request_id: 1,
            peer_id: [3; 32],
            model_id: [4; 32],
            session: 1,
            layer: 0,
            start: 0,
            tokens,
            input,
        };
        assert!(encode(&message).is_err(), "{tokens}");
    }
    // A request that arrives with a token count that does not divide its input, or a truncated or longer frame, is refused.
    let good = Message::AttendTokens {
        request_id: 1,
        peer_id: [3; 32],
        model_id: [4; 32],
        session: 9,
        layer: 2,
        start: 4,
        tokens: 2,
        input: vec![0.5; 8],
    };
    let mut frame = encode(&good).unwrap();
    // Header 15, peer and model 64, session 8, layer 4, start 4: the token count follows.
    let at = 4 + 15 + 64 + 8 + 4 + 4;
    frame[at..at + 4].copy_from_slice(&3u32.to_be_bytes());
    assert!(read_message(&mut frame.as_slice()).is_err());
    frame[at..at + 4].copy_from_slice(&0u32.to_be_bytes());
    assert!(read_message(&mut frame.as_slice()).is_err());
    let whole = encode(&good).unwrap();
    assert!(read_message(&mut &whole[..whole.len() - 1]).is_err());
    let end = Message::AttendEnd {
        request_id: 5,
        peer_id: [3; 32],
        model_id: [4; 32],
        session: 9,
    };
    let frame = encode(&end).unwrap();
    assert_eq!(frame.len(), 4 + 15 + 72);
    assert_eq!(read_message(&mut frame.as_slice()).unwrap(), end);
    assert_eq!(end.request_id(), 5);
    let mut longer = frame.clone();
    longer.push(0);
    let length = (longer.len() - 4) as u32;
    longer[0..4].copy_from_slice(&length.to_be_bytes());
    assert!(read_message(&mut longer.as_slice()).is_err());
}

fn groups(experts: Vec<u32>, tokens: Vec<u32>, input: Vec<f32>) -> Message {
    Message::ExecuteGroups {
        request_id: 21,
        peer_id: [3; 32],
        model_id: [4; 32],
        experts,
        tokens,
        input,
    }
}

#[test]
fn groups_of_experts_round_trip_in_one_frame_and_every_malformed_one_is_refused() {
    // Three groups of 1, 2 and 3 tokens over rows of 4 values: 24 values, the table of three groups (8 bytes each) between the ids and the vector.
    let good = groups(
        vec![7, 5, 4000],
        vec![1, 2, 3],
        (0..24).map(|i| i as f32 * 0.25 - 3.).collect(),
    );
    let frame = encode(&good).unwrap();
    assert_eq!(frame.len(), 4 + 15 + 68 + 3 * 8 + 4 + 24 * 4);
    assert_eq!(read_message(&mut frame.as_slice()).unwrap(), good);
    assert_eq!(good.request_id(), 21);
    // The widest one: sixteen groups of sixteen tokens do not fit, but the frame limit holds for the most the vector may carry.
    let widest = groups(
        (0..16).collect(),
        vec![1; 16],
        vec![0.5; MAX_ELEMENTS - 2 * 16 - (MAX_ELEMENTS - 2 * 16) % 16],
    );
    let frame = encode(&widest).unwrap();
    assert!(frame.len() <= 4 + MAX_FRAME);
    assert_eq!(read_message(&mut frame.as_slice()).unwrap(), widest);
    // No group, too many, ids and token counts that disagree, a repeated or out of range expert, no tokens, too many tokens, an input that is not a whole number of rows,
    // an empty one, one too long for the frame with its table, a non-finite value.
    for (experts, tokens, input) in [
        (vec![], vec![], vec![0.5; 4]),
        ((0..17).collect(), vec![1; 17], vec![0.5; 17]),
        (vec![1, 2], vec![1], vec![0.5; 4]),
        (vec![1, 1], vec![1, 1], vec![0.5; 4]),
        (vec![MAX_EXPERTS as u32], vec![1], vec![0.5; 4]),
        (vec![1], vec![0], vec![0.5; 4]),
        (vec![1], vec![17], vec![0.5; 17 * 4]),
        (vec![1, 2], vec![1, 2], vec![0.5; 10]),
        (vec![1], vec![1], vec![]),
        (vec![1], vec![1], vec![0.5; MAX_ELEMENTS]),
        (vec![1], vec![2], vec![0.5, f32::NAN, 1., 2.]),
    ] {
        let message = groups(experts.clone(), tokens.clone(), input);
        assert!(encode(&message).is_err(), "{experts:?} {tokens:?}");
    }
    // A frame that arrives with its count, a token count or its length changed is refused.
    let mut frame = encode(&good).unwrap();
    let count = 4 + 15 + 64;
    let mut wrong = frame.clone();
    wrong[count..count + 4].copy_from_slice(&0u32.to_be_bytes());
    assert!(read_message(&mut wrong.as_slice()).is_err());
    wrong[count..count + 4].copy_from_slice(&17u32.to_be_bytes());
    assert!(read_message(&mut wrong.as_slice()).is_err());
    let mut wrong = frame.clone();
    // The token count of the first group: 1 becomes 2, so 24 values are not a whole number of rows of 3 tokens.
    wrong[count + 8..count + 12].copy_from_slice(&0u32.to_be_bytes());
    assert!(read_message(&mut wrong.as_slice()).is_err());
    frame.pop();
    assert!(read_message(&mut frame.as_slice()).is_err());
}
