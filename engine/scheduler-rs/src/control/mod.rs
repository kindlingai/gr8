//! The S2 control links between ranks: the rank bootstrap over TCP and its agreements (`bootstrap`), the framed socket
//! (`io`), the frames (`wire`), the event boundary gate (`gate`) and the head's and workers' event channels
//! (`channel`). The C++ headers s2/bootstrap.h, control_io.h, control_protocol.h, control_channel.h and event_gate.h
//! are facades over these through `g6sched.h` (`ffi`). The bytes on the links, the refusals' messages, the timeouts and
//! the order of sends and receives are the C++'s.
//!
//! No thread is started here: the C++ threads call in. On the head the control thread runs `Endpoint::event`, the
//! compute thread `boundary`, `applied`, `wait_notice` and `sync`, and the watcher `quit` and `fail`. On a worker the
//! control thread runs `receive_events`, the compute thread the same calls as the head's, and the watcher `fail`.

pub mod bootstrap;
pub mod channel;
pub mod ffi;
pub mod gate;
pub mod io;
mod sys;
pub mod wire;

use std::borrow::Cow;

/// Why a control call failed: refused with the message the C++ threw, or a C callback threw (the facade holds its
/// exception).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fail {
    /// the refusal's message (bytes: an agreement's words are copied in as they came)
    Refused(Cow<'static, [u8]>),
    /// a callback returned nonzero
    Hook,
}

/// A control call's result.
pub type R<T> = Result<T, Fail>;

/// A refusal with a fixed message.
pub fn refused(what: &'static str) -> Fail {
    Fail::Refused(Cow::Borrowed(what.as_bytes()))
}

/// The rank counts one engine's control links serve: TP1 to TP6, and TP8 (seven peers on the mesh fabric). TP7 stays
/// refused: no GLM width splits its 64 heads seven ways evenly, and the recorded control transcripts refuse it. The
/// refusals keep their recorded messages ("expected TP1 to TP6 ranks"), so the transcripts hash as before.
pub fn rank_count_ok(nr: u32) -> bool {
    (1..=6).contains(&nr) || nr == 8
}

/// `Ok(())`, or the refusal `what` when `ok` is false.
pub fn require(ok: bool, what: &'static str) -> R<()> {
    if ok {
        Ok(())
    } else {
        Err(refused(what))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::channel::{Endpoint, Link};
    use crate::control::gate::Agreement;
    use crate::control::io::Io;
    use crate::control::wire::{Ack, Notice};
    use std::os::fd::IntoRawFd;
    use std::os::unix::net::UnixStream;

    #[test]
    fn rank_counts() {
        for n in [1, 2, 3, 4, 5, 6, 8] {
            assert!(rank_count_ok(n), "{n}");
        }
        for n in [0, 7, 9, 16] {
            assert!(!rank_count_ok(n), "{n}");
        }
    }

    // TP8: an agreement of 8 ranks is ready only after all 8 ACK with one state hash; 7 and 9 are refused
    #[test]
    fn agreement_of_eight() {
        let n = Notice::default();
        assert!(Agreement::new(7, n).is_err() && Agreement::new(9, n).is_err());
        let mut a = Agreement::new(8, n).unwrap();
        for r in 0..8 {
            assert!(!a.ready());
            a.ack(&Ack { notice: n, rank: r, state_hash: 77, room: 100 + r }).unwrap();
        }
        assert!(a.ready());
        assert_eq!(a.agreed_hash(), Ok(77));
        assert_eq!(a.room(), Ok(100));
        let mut d = Agreement::new(8, n).unwrap();
        d.ack(&Ack { notice: n, rank: 3, state_hash: 1, room: u32::MAX }).unwrap();
        assert!(d.ack(&Ack { notice: n, rank: 3, state_hash: 1, room: u32::MAX }).is_err());
        assert!(d.ack(&Ack { notice: n, rank: 8, state_hash: 1, room: u32::MAX }).is_err());
        assert!(d.ack(&Ack { notice: n, rank: 4, state_hash: 2, room: u32::MAX }).is_err());
    }

    // the head takes 7 peers (TP8) and refuses 6 (TP7)
    #[test]
    fn head_of_eight() {
        let pairs: Vec<(Io, Io)> = (0..7)
            .map(|_| {
                let (a, b) = UnixStream::pair().unwrap();
                (Io::new(a.into_raw_fd()).unwrap(), Io::new(b.into_raw_fd()).unwrap())
            })
            .collect();
        assert!(Endpoint::head(1, pairs.iter().map(|p| Link::new(&p.0)).collect()).is_ok());
        assert!(Endpoint::head(1, pairs[..6].iter().map(|p| Link::new(&p.0)).collect()).is_err());
        assert!(Endpoint::head(1, pairs[..5].iter().map(|p| Link::new(&p.0)).collect()).is_ok());
    }
}

impl Fail {
    /// The refusal's message, or empty for a callback's failure.
    pub fn message(&self) -> &[u8] {
        match self {
            Fail::Refused(m) => m,
            Fail::Hook => b"",
        }
    }
}
