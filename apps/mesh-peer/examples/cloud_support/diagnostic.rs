//! Local experiment diagnostics; never a peer wire message or retry instruction.
use serde_json::{Value, json};
use std::{error::Error, io};

pub fn record(error: &(dyn Error + 'static)) -> Value {
    let mut cause = error;
    let mut kind = None;
    loop {
        if let Some(error) = cause.downcast_ref::<io::Error>() {
            kind = Some(error.kind());
            break;
        }
        match cause.source() {
            Some(source) => cause = source,
            None => break,
        }
    }
    let code = match kind {
        Some(io::ErrorKind::TimedOut) => "timed_out",
        Some(io::ErrorKind::WouldBlock) => "busy",
        Some(io::ErrorKind::ConnectionRefused) => "connection_refused",
        Some(io::ErrorKind::ConnectionReset) => "connection_reset",
        Some(io::ErrorKind::ConnectionAborted) => "connection_aborted",
        Some(io::ErrorKind::NotConnected) => "not_connected",
        Some(io::ErrorKind::UnexpectedEof) => "unexpected_eof",
        Some(io::ErrorKind::PermissionDenied) => "permission_denied",
        Some(io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData) => "invalid_input",
        _ => "other",
    };
    json!({"schema":"mesh-cloud-generation-error-v1","code":code,
           "message":error.to_string().chars().take(2048).collect::<String>()})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_error_not_message_controls_classification() {
        for (kind, code) in [
            (io::ErrorKind::TimedOut, "timed_out"),
            (io::ErrorKind::WouldBlock, "busy"),
            (io::ErrorKind::PermissionDenied, "permission_denied"),
            (io::ErrorKind::ConnectionRefused, "connection_refused"),
            (io::ErrorKind::Other, "other"),
        ] {
            let value = record(&io::Error::new(kind, "timeout deadline TimedOut"));
            assert_eq!(value["code"], code);
            assert_eq!(value["schema"], "mesh-cloud-generation-error-v1");
        }
    }
    #[test]
    fn unicode_message_is_bounded_and_json_remains_valid() {
        let value = record(&io::Error::other("界".repeat(3000)));
        assert_eq!(value["message"].as_str().unwrap().chars().count(), 2048);
        assert!(serde_json::from_str::<Value>(&value.to_string()).is_ok());
    }
}
