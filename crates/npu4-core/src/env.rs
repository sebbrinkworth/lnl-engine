//! Runtime tuning switches. Every switch is optional; defaults are the
//! measured Lunar Lake winners.

/// Boolean switch: `0` / `false` / `off` disable, anything else enables,
/// unset keeps `default`.
pub fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        }
        Err(_) => default,
    }
}

/// Parsed numeric switch; `None` when unset or malformed.
pub fn env_parse<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_and_numbers_parse() {
        // Names are unique to this test, so parallel tests never observe them.
        std::env::set_var("LNL_TEST_FLAG_OFF", "off");
        std::env::set_var("LNL_TEST_FLAG_ON", "1");
        std::env::set_var("LNL_TEST_NUM", " 42 ");
        assert!(!env_flag("LNL_TEST_FLAG_OFF", true));
        assert!(env_flag("LNL_TEST_FLAG_ON", false));
        assert!(env_flag("LNL_TEST_FLAG_UNSET", true));
        assert_eq!(env_parse::<usize>("LNL_TEST_NUM"), Some(42));
        assert_eq!(env_parse::<usize>("LNL_TEST_FLAG_OFF"), None);
    }
}
