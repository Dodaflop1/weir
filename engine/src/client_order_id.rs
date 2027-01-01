//! The client order id of design 0031 (§3.2): the same bytes as Python's
//! `weir.reconcile.order_id`, so a Rust process that sends orders names them as
//! the reconciliation expects.

/// Crockford's base 32, lower case.
const DIGITS: &[u8; 32] = b"0123456789abcdefghjkmnpqrstvwxyz";
/// `w` and the 13 base-32 digits of a 64-bit hash.
const BASE: usize = 14;

/// FNV-1a 64, one piece at a time.
struct Fnv(u64);

impl Fnv {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// `x` in decimal at the end of `buf`: the digits, no leading zeros.
fn decimal(mut x: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut at = buf.len();
    for slot in buf.iter_mut().rev() {
        *slot = b'0' + (x % 10) as u8;
        x /= 10;
        at -= 1;
        if x == 0 {
            break;
        }
    }
    buf.get(at..).unwrap_or(&[])
}

/// The client order id to send an order under, written into `out` as ASCII;
/// returns its length.
///
/// `fingerprint` is the program's ([`Program::fingerprint`](crate::Program::fingerprint)),
/// `t_us` the order's anchor (the start of the bar it was decided on, in
/// microseconds since 1970), and `n` how many bars later it is sent again (0
/// the first time). `reason` is the order's: `entry`, `exit`, `stop`,
/// `target`, `close`, `rest`, `liquidation`, `rebalance`, `delist`, and those
/// of `docs/design/0034`, §13. A stop's and a target's anchor is their
/// entry's, so they can be sent with it.
///
/// The id is the one Python's live intents carry and `weir.reconcile` matches
/// real fills by. An `n` of a million or more doesn't fit: nothing is written
/// and the length is 0. It never allocates and never panics.
///
/// ```
/// let mut out = [0u8; 21];
/// let len = weir_signals::order_id(1, 2, "A", "entry", 3, &mut out);
/// assert_eq!(&out[..len], b"wdzpje801q810f.3");
/// ```
pub fn order_id(fingerprint: u64, t_us: i64, instrument: &str, reason: &str, n: u32, out: &mut [u8; 21]) -> usize {
    if n >= 1_000_000 {
        return 0;
    }
    let mut digits = [0u8; 20];
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for k in (0..16).rev() {
        let nibble = (fingerprint >> (4 * k)) & 15;
        h.write(&[b"0123456789abcdef"[nibble as usize]]);
    }
    h.write(b"|");
    if t_us < 0 {
        h.write(b"-");
    }
    h.write(decimal(t_us.unsigned_abs(), &mut digits));
    h.write(b"|");
    h.write(instrument.as_bytes());
    h.write(b"|");
    h.write(reason.as_bytes());

    out[0] = b'w';
    for (k, slot) in out[1..BASE].iter_mut().enumerate() {
        *slot = DIGITS[((h.0 >> (60 - 5 * k)) & 31) as usize];
    }
    out[BASE] = b'.';
    let suffix = decimal(u64::from(n), &mut digits); // at most 6 digits
    let end = BASE + 1 + suffix.len();
    out[BASE + 1..end].copy_from_slice(suffix);
    end
}

#[cfg(test)]
mod tests {
    use super::order_id;

    fn id(fp: u64, t: i64, inst: &str, why: &str, n: u32) -> String {
        let mut out = [0u8; 21];
        let len = order_id(fp, t, inst, why, n, &mut out);
        String::from_utf8(out[..len].to_vec()).unwrap()
    }

    /// The same keys and the same ids as `tests/test_order_ids.py`'s
    /// `RustAgrees`.
    #[test]
    fn hand_picked_keys() {
        assert_eq!(id(1, 2, "A", "entry", 3), "wdzpje801q810f.3");
        for (fp, t, inst, why, n, want) in KEYS {
            assert_eq!(id(*fp, *t, inst, why, *n), *want);
        }
    }

    const KEYS: &[(u64, i64, &str, &str, u32, &str)] = &[
        (0, 0, "", "", 0, "w0tkr1hy1cdg6h.0"),
        (18446744073709551615, 1704067200000000, "EUR_USD", "stop", 12, "w4nt8q6x1f3nq9.12"),
        (7, -1, "é", "rebalance", 999999, "w384nbm28cr8c5.999999"),
        (9223372036854775808, i64::MIN, "a|b", "sync", 0, "wftnvfdsd374j1.0"),
        (12345, 9223372036854775807, "BTC-USDT", "rest", 100000, "wffqspyd97exb2.100000"),
    ];

    #[test]
    fn a_count_that_does_not_fit() {
        let mut out = [7u8; 21];
        assert_eq!(order_id(1, 2, "A", "entry", 1_000_000, &mut out), 0);
        assert_eq!(out, [7u8; 21]);
        assert_eq!(id(1, 2, "A", "entry", 999_999).len(), 21);
        assert_eq!(id(1, 2, "A", "entry", u32::MAX), "");
    }

    /// 10,000 random keys, made here and in Python by the same generator
    /// (splitmix64): one hash over every id must be the same on both sides.
    #[test]
    #[cfg_attr(miri, ignore = "10,000 keys")]
    fn agrees_with_python_on_random_keys() {
        let mut state = 31u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let names = ["AAPL", "EUR_USD", "BTC-USDT", "é", "", "a|b", "日経", "x y"];
        let reasons = [
            "entry", "exit", "stop", "target", "close", "rebalance", "liquidation", "delist", "rest", "sync",
            "account_level",
        ];
        let mut all = super::Fnv(0xcbf2_9ce4_8422_2325);
        for _ in 0..10_000 {
            let (fp, t) = (next(), next() as i64 >> (next() % 40));
            let inst = format!("{}{}", names[(next() % 8) as usize], next() % 1000);
            let why = reasons[(next() % 11) as usize];
            let n = (next() % 1_000_000) as u32 >> (next() % 20);
            all.write(id(fp, t, &inst, why, n).as_bytes());
            all.write(b"\n");
        }
        assert_eq!(all.0, 0xf351ea7d9619fe4d);
    }
}
