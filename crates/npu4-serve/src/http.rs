//! The small part of HTTP/1.1 the server needs.

use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;

use npu4_backend::Res;

const MAX_HEADER: usize = 1 << 20;
const MAX_BODY: usize = 64 << 20;

#[derive(Debug, Default, PartialEq)]
pub struct Request {
    pub method: String,
    /// Without the query string.
    pub path: String,
    pub body: Vec<u8>,
}

/// Buffered reads that keep what lies beyond the current item.
struct Reader<'a, S> {
    io: &'a mut S,
    buf: Vec<u8>,
    at: usize,
}

impl<S: Read> Reader<'_, S> {
    fn fill(&mut self) -> Res<()> {
        let mut tmp = [0u8; 16384];
        loop {
            match self.io.read(&mut tmp) {
                Ok(0) => return Err("connection closed inside a request".into()),
                Ok(n) => {
                    self.buf.extend_from_slice(&tmp[..n]);
                    return Ok(());
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    /// Bytes up to `end`, which is consumed but not returned.
    fn until(&mut self, end: &[u8], limit: usize) -> Res<Vec<u8>> {
        let mut from = self.at;
        loop {
            if let Some(i) = self.buf[from..].windows(end.len()).position(|w| w == end) {
                let out = self.buf[self.at..from + i].to_vec();
                self.at = from + i + end.len();
                return Ok(out);
            }
            if self.buf.len() - self.at > limit {
                return Err("header too large".into());
            }
            from = self.at.max((self.buf.len() + 1).saturating_sub(end.len()));
            self.fill()?;
        }
    }

    fn take(&mut self, n: usize, out: &mut Vec<u8>) -> Res<()> {
        if out.len() + n > MAX_BODY {
            return Err("body too large".into());
        }
        while self.buf.len() - self.at < n {
            self.fill()?;
        }
        out.extend_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        if self.at > 1 << 20 {
            self.buf.drain(..std::mem::take(&mut self.at));
        }
        Ok(())
    }
}

/// Read one request, with a `Content-Length` or chunked body.
pub fn read_request<S: Read + Write>(io: &mut S) -> Res<Request> {
    let mut r = Reader { io, buf: Vec::new(), at: 0 };
    let head = r.until(b"\r\n\r\n", MAX_HEADER)?;
    let head = String::from_utf8_lossy(&head);
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let (Some(method), Some(target)) = (first.next(), first.next()) else {
        return Err("malformed request line".into());
    };
    let (mut length, mut chunked, mut expects) = (None, false, false);
    for (name, value) in lines.filter_map(|l| l.split_once(':')) {
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "content-length" => {
                let n: usize = value.parse().map_err(|_| "bad content-length")?;
                if length.replace(n).is_some_and(|old| old != n) {
                    return Err("conflicting content-length".into());
                }
            }
            "transfer-encoding" => chunked = value.to_ascii_lowercase().ends_with("chunked"),
            "expect" => expects = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    if length.is_some_and(|n| n > MAX_BODY) {
        return Err("body too large".into());
    }
    if expects {
        r.io.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(|e| e.to_string())?;
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let line = r.until(b"\r\n", 1024)?;
            let line = String::from_utf8_lossy(&line);
            let size = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size, 16).map_err(|_| "bad chunk size")?;
            if size == 0 {
                break;
            }
            if size > MAX_BODY {
                return Err("body too large".into());
            }
            r.take(size, &mut body)?;
            if !r.until(b"\r\n", 2)?.is_empty() {
                return Err("bad chunk terminator".into());
            }
        }
    } else {
        r.take(length.unwrap_or(0), &mut body)?;
    }
    let path = target.split('?').next().unwrap_or("/").to_string();
    Ok(Request { method: method.to_string(), path, body })
}

/// Response header block. `cors` is the origin allowed to call from a browser.
pub fn response_head(status: &str, content_type: &str, length: Option<usize>, cors: Option<&str>) -> String {
    let mut h = format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nConnection: close\r\nCache-Control: no-cache\r\n");
    if let Some(n) = length {
        h += &format!("Content-Length: {n}\r\n");
    }
    if let Some(origin) = cors {
        h += &format!(
            "Access-Control-Allow-Origin: {origin}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key\r\nAccess-Control-Max-Age: 86400\r\n"
        );
    }
    h + "\r\n"
}

/// Whether the client hung up, checked without consuming input.
pub fn peer_closed(stream: &TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    let mut b = 0u8;
    // SAFETY: one writable byte and a live descriptor.
    let n = unsafe {
        libc::recv(stream.as_raw_fd(), (&raw mut b).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT)
    };
    n == 0 || n < 0 && !matches!(std::io::Error::last_os_error().kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Delivers input in small pieces and records output.
    struct Pipe<'a>(&'a [u8], usize, Vec<u8>);

    impl Read for Pipe<'_> {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            let n = self.1.min(self.0.len()).min(b.len());
            b[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    impl Write for Pipe<'_> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.2.write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn requests_in_any_fragmentation() {
        let plain = "POST /v1/x?a=b HTTP/1.1\r\nHost: h\r\ncontent-LENGTH: 5\r\n\r\nhelloEXTRA";
        let chunked = "POST /v1/x HTTP/1.1\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n\
                       2;ext=1\r\nhe\r\n3\r\nllo\r\n0\r\n\r\n";
        for text in [plain, chunked] {
            for step in [1, 2, 3, 7, 1000] {
                let mut p = Pipe(text.as_bytes(), step, Vec::new());
                let r = read_request(&mut p).unwrap();
                assert_eq!(r, Request { method: "POST".into(), path: "/v1/x".into(), body: b"hello".to_vec() });
                assert_eq!(p.2.starts_with(b"HTTP/1.1 100"), text == chunked);
            }
        }
    }

    #[test]
    fn bad_requests_are_errors() {
        for text in [
            "",
            "GET\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: 9\r\n\r\nshort",
            "POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab",
            "POST / HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n",
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n",
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nabcd\r\n0\r\n\r\n",
        ] {
            assert!(read_request(&mut Pipe(text.as_bytes(), 64, Vec::new())).is_err(), "{text:?}");
        }
    }
}
