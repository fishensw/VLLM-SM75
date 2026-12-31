//! Multimodal media decode concurrency pool, SSRF URL policy, and header dimension sniffing.
//!
//! Designed for shared reuse across OpenAI (`/v1/chat/completions`) and Anthropic
//! (`/v1/messages`) gateways without blocking Tokio worker threads or adding external crates.

use crate::executor::VideoInputSource;
use sm75_core::step::DecodedVideo;
use sm75_core::{DecodedImage, Result, Sm75Error};
use sm75_tokenizer::decode_base64;
use sha2::{Digest, Sha256};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Default maximum concurrent image decode jobs across the server process.
pub const DEFAULT_MAX_CONCURRENT_IMAGE_DECODES: usize = 8;

/// Maximum local or base64-decoded image payload accepted by the fallback server decoder (64 MiB).
pub const MAX_IMAGE_FILE_BYTES_FALLBACK: usize = 64 * 1024 * 1024;

/// Maximum local or base64-decoded video payload accepted by policy/fallback decoder (128 MiB).
pub const MAX_VIDEO_FILE_BYTES_FALLBACK: usize = 128 * 1024 * 1024;

/// Hard maximum image width enforced during header sniffing (matches `sm75-vision`).
pub const MAX_IMAGE_WIDTH: u32 = 16_384;

/// Hard maximum image height enforced during header sniffing (matches `sm75-vision`).
pub const MAX_IMAGE_HEIGHT: u32 = 16_384;

/// Hard maximum image pixel count (`width * height <= 64_000_000`, matches `sm75-vision`).
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;

/// Environment variable overriding blocked SSRF hosts with a comma-separated allowlist.
pub const ENV_IMAGE_ALLOWED_HOSTS: &str = "SM75_IMAGE_ALLOWED_HOSTS";

/// Environment variable overriding `MediaDecodePool` concurrency (defaults to 8).
pub const ENV_IMAGE_DECODE_CONCURRENCY: &str = "SM75_IMAGE_DECODE_CONCURRENCY";

/// Image formats recognized via magic-byte header probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedImageFormat {
    Jpeg,
    Png,
    WebP,
    Gif,
}

/// Probe image format and `(width, height)` from raw encoded magic bytes without full decoding.
///
/// Supports JPEG (SOF markers), PNG (`IHDR`), WebP (`VP8X` / `VP8 ` / `VP8L`), and GIF (`87a`/`89a`).
pub fn sniff_image_info(raw_bytes: &[u8]) -> Option<(DetectedImageFormat, u32, u32)> {
    if raw_bytes.len() >= 24
        && &raw_bytes[0..8] == b"\x89PNG\r\n\x1a\n"
        && &raw_bytes[12..16] == b"IHDR"
    {
        let w = u32::from_be_bytes([raw_bytes[16], raw_bytes[17], raw_bytes[18], raw_bytes[19]]);
        let h = u32::from_be_bytes([raw_bytes[20], raw_bytes[21], raw_bytes[22], raw_bytes[23]]);
        return Some((DetectedImageFormat::Png, w, h));
    }

    if raw_bytes.len() >= 10
        && (&raw_bytes[0..6] == b"GIF87a" || &raw_bytes[0..6] == b"GIF89a")
    {
        let w = u16::from_le_bytes([raw_bytes[6], raw_bytes[7]]) as u32;
        let h = u16::from_le_bytes([raw_bytes[8], raw_bytes[9]]) as u32;
        return Some((DetectedImageFormat::Gif, w, h));
    }

    if raw_bytes.len() >= 16 && &raw_bytes[0..4] == b"RIFF" && &raw_bytes[8..12] == b"WEBP" {
        if let Some((w, h)) = sniff_webp_dimensions(raw_bytes) {
            return Some((DetectedImageFormat::WebP, w, h));
        }
    }

    if raw_bytes.len() >= 4 && raw_bytes[0] == 0xff && raw_bytes[1] == 0xd8 && raw_bytes[2] == 0xff {
        if let Some((w, h)) = sniff_jpeg_dimensions(raw_bytes) {
            return Some((DetectedImageFormat::Jpeg, w, h));
        }
    }

    None
}

fn sniff_webp_dimensions(b: &[u8]) -> Option<(u32, u32)> {
    let chunk = b.get(12..16)?;
    match chunk {
        b"VP8X" if b.len() >= 30 => {
            let w = u32::from_le_bytes([b[24], b[25], b[26], 0]).checked_add(1)?;
            let h = u32::from_le_bytes([b[27], b[28], b[29], 0]).checked_add(1)?;
            Some((w, h))
        }
        b"VP8 " if b.len() >= 30 => {
            if b[23] != 0x9d || b[24] != 0x01 || b[25] != 0x2a {
                return None;
            }
            let w = (u16::from_le_bytes([b[26], b[27]]) & 0x3fff) as u32;
            let h = (u16::from_le_bytes([b[28], b[29]]) & 0x3fff) as u32;
            Some((w, h))
        }
        b"VP8L" if b.len() >= 25 => {
            if b[20] != 0x2f {
                return None;
            }
            let bits = u32::from_le_bytes([b[21], b[22], b[23], b[24]]);
            let w = (bits & 0x3fff) + 1;
            let h = ((bits >> 14) & 0x3fff) + 1;
            Some((w, h))
        }
        _ => None,
    }
}

fn sniff_jpeg_dimensions(b: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i < b.len() {
        while i < b.len() && b[i] == 0xff {
            i += 1;
        }
        if i >= b.len() {
            return None;
        }
        let marker = b[i];
        i += 1;
        // Stop on EOI or SOS (scan data follows).
        if marker == 0xd9 || marker == 0xda {
            return None;
        }
        // Standalone markers carry no segment length field.
        if marker == 0x01 || (0xd0..=0xd8).contains(&marker) {
            continue;
        }
        if i + 2 > b.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([b[i], b[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > b.len() {
            return None;
        }
        let is_sof = matches!(
            marker,
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf
        );
        if is_sof {
            if seg_len < 7 || i + 7 > b.len() {
                return None;
            }
            let h = u16::from_be_bytes([b[i + 3], b[i + 4]]) as u32;
            let w = u16::from_be_bytes([b[i + 5], b[i + 6]]) as u32;
            return Some((w, h));
        }
        i += seg_len;
    }
    None
}

/// Sniff `(width, height)` for JPEG/PNG/WebP/GIF headers, falling back to `(1, 1)` when unknown.
pub fn sniff_image_dimensions(raw_bytes: &[u8]) -> (u32, u32) {
    match sniff_image_info(raw_bytes) {
        Some((_, w, h)) => (w.max(1), h.max(1)),
        None => (1, 1),
    }
}

/// Validate sniffed header dimensions against hard SM75 decompression-bomb caps.
pub fn validate_sniffed_dimensions(raw_bytes: &[u8]) -> Result<(u32, u32)> {
    let Some((_, w, h)) = sniff_image_info(raw_bytes) else {
        return Ok((1, 1));
    };
    if w == 0 || h == 0 {
        return Err(Sm75Error::Vision(format!(
            "invalid image dimensions {w}x{h}: width and height must be > 0"
        )));
    }
    if w > MAX_IMAGE_WIDTH || h > MAX_IMAGE_HEIGHT {
        return Err(Sm75Error::Vision(format!(
            "image dimensions {w}x{h} exceed maximum {MAX_IMAGE_WIDTH}x{MAX_IMAGE_HEIGHT}"
        )));
    }
    let pixels = (w as u64).checked_mul(h as u64).ok_or_else(|| {
        Sm75Error::Vision(format!("image dimensions {w}x{h} overflow u64"))
    })?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(Sm75Error::Vision(format!(
            "image pixel count {pixels} ({w}x{h}) exceeds maximum {MAX_IMAGE_PIXELS}"
        )));
    }
    Ok((w, h))
}

fn sha256_bytes_digest(raw_bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(raw_bytes);
    let mut content_hash = [0u8; 32];
    content_hash.copy_from_slice(&digest);
    content_hash
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_utf8(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(Sm75Error::Vision(format!(
                    "truncated percent-escape in file URL '{input}'"
                )));
            }
            let (Some(hi), Some(lo)) =
                (decode_hex_nibble(bytes[i + 1]), decode_hex_nibble(bytes[i + 2]))
            else {
                return Err(Sm75Error::Vision(format!(
                    "invalid percent-escape in file URL '{input}'"
                )));
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|e| Sm75Error::Vision(format!("non-UTF-8 file URL path '{input}': {e}")))
}

pub fn parse_file_url_to_path(url: &str) -> Result<PathBuf> {
    let rest = url
        .get(7..)
        .ok_or_else(|| Sm75Error::Vision(format!("invalid file:// image URL '{url}'")))?;
    let path_part = if rest
        .get(..10)
        .is_some_and(|s| s.eq_ignore_ascii_case("localhost/"))
    {
        rest.get(9..).unwrap_or("")
    } else {
        rest
    };
    let decoded = percent_decode_utf8(path_part)?;
    if decoded.is_empty() {
        return Err(Sm75Error::Vision("empty file:// image URL path".to_string()));
    }
    #[cfg(windows)]
    {
        let b = decoded.as_bytes();
        if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
            return Ok(PathBuf::from(&decoded[1..]));
        }
    }
    Ok(PathBuf::from(decoded))
}

/// Allowlist-capable SSRF guard for remote image URLs.
#[derive(Debug, Clone, Default)]
pub struct SsrfPolicy {
    exact_hosts: Vec<String>,
    suffix_hosts: Vec<String>,
    exact_ips: Vec<IpAddr>,
}

impl SsrfPolicy {
    /// Strict default policy blocking loopback, private, link-local, CGNAT, and cloud metadata.
    pub fn strict() -> Self {
        Self::default()
    }

    /// Build policy from comma-separated allowlist entries (host, `.suffix`, or IP literal).
    pub fn from_allowlist_str(raw: &str) -> Self {
        let mut policy = Self::default();
        for item in raw.split(',') {
            let entry = item.trim().to_ascii_lowercase();
            let entry = entry.trim_end_matches('.');
            if entry.is_empty() {
                continue;
            }
            let unbracketed = entry
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(entry);
            if let Ok(ip) = unbracketed.parse::<IpAddr>() {
                policy.exact_ips.push(normalize_ip(ip));
            } else if entry.starts_with('.') && entry.len() > 1 {
                policy.suffix_hosts.push(entry.to_string());
            } else {
                policy.exact_hosts.push(entry.to_string());
            }
        }
        policy
    }

    /// Build policy from the `SM75_IMAGE_ALLOWED_HOSTS` environment variable.
    pub fn from_env() -> Self {
        match std::env::var(ENV_IMAGE_ALLOWED_HOSTS) {
            Ok(raw) => Self::from_allowlist_str(&raw),
            Err(_) => Self::strict(),
        }
    }

    fn is_exact_allowlisted_host(&self, host: &str) -> bool {
        self.exact_hosts.iter().any(|h| h == host)
    }

    fn is_allowlisted_host(&self, host: &str) -> bool {
        if self.is_exact_allowlisted_host(host) {
            return true;
        }
        self.suffix_hosts
            .iter()
            .any(|sfx| host.len() > sfx.len() && host.ends_with(sfx))
    }

    fn is_allowlisted_ip(&self, ip: IpAddr) -> bool {
        let norm = normalize_ip(ip);
        self.exact_ips.contains(&norm)
    }

    /// Validate a remote `http://` or `https://` URL offline (no DNS lookup).
    pub fn validate_remote_url(&self, url: &str) -> Result<()> {
        let (scheme, host, _port) = parse_http_url_host(url)?;
        if !matches!(scheme.as_str(), "http" | "https") {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): unsupported scheme '{scheme}://'"
            )));
        }
        self.validate_host(&host, url)
    }

    /// Validate a remote URL including DNS resolution (for callers performing actual HTTP fetch).
    pub fn validate_remote_url_with_dns(&self, url: &str) -> Result<()> {
        let (scheme, host, port) = parse_http_url_host(url)?;
        if !matches!(scheme.as_str(), "http" | "https") {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): unsupported scheme '{scheme}://'"
            )));
        }
        self.validate_host(&host, url)?;
        if self.is_allowlisted_host(&host) {
            return Ok(());
        }
        let default_port = if scheme == "https" { 443 } else { 80 };
        let target_port = port.unwrap_or(default_port);
        let addrs = (host.as_str(), target_port).to_socket_addrs().map_err(|e| {
            Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): failed to resolve host '{host}': {e}"
            ))
        })?;
        let mut saw_addr = false;
        for sock in addrs {
            saw_addr = true;
            let ip = normalize_ip(sock.ip());
            if self.is_allowlisted_ip(ip) {
                continue;
            }
            if is_cloud_metadata_ip(ip) || is_blocked_ip(ip) {
                return Err(Sm75Error::Vision(format!(
                    "blocked remote image URL (SSRF policy): host '{host}' resolved to restricted IP {ip}"
                )));
            }
        }
        if !saw_addr {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): host '{host}' resolved to no addresses"
            )));
        }
        Ok(())
    }

    fn validate_host(&self, host: &str, url: &str) -> Result<()> {
        if host.is_empty() {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): empty host in '{url}'"
            )));
        }

        // Metadata endpoints require an explicit exact allowlist match (never wildcard suffix).
        if is_cloud_metadata_host(host) {
            if self.is_exact_allowlisted_host(host) {
                return Ok(());
            }
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): cloud metadata host '{host}' is forbidden"
            )));
        }

        if let Some(ip) = parse_literal_or_obfuscated_ip(host) {
            let norm = normalize_ip(ip);
            if is_cloud_metadata_ip(norm) {
                if self.is_allowlisted_ip(norm) {
                    return Ok(());
                }
                return Err(Sm75Error::Vision(format!(
                    "blocked remote image URL (SSRF policy): cloud metadata IP {norm} is forbidden"
                )));
            }
            if self.is_allowlisted_ip(norm) || self.is_exact_allowlisted_host(host) {
                return Ok(());
            }
            if is_blocked_ip(norm) {
                return Err(Sm75Error::Vision(format!(
                    "blocked remote image URL (SSRF policy): restricted IP address {norm}"
                )));
            }
            return Ok(());
        }

        if self.is_allowlisted_host(host) {
            return Ok(());
        }

        if host == "localhost"
            || host.ends_with(".localhost")
            || host.ends_with(".local")
            || host.ends_with(".internal")
        {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): private/local hostname '{host}' is forbidden"
            )));
        }

        Ok(())
    }
}

fn parse_http_url_host(url: &str) -> Result<(String, String, Option<u16>)> {
    let trimmed = url.trim();
    let Some(scheme_end) = trimmed.find("://") else {
        return Err(Sm75Error::Vision(format!(
            "blocked remote image URL (SSRF policy): missing scheme in '{trimmed}'"
        )));
    };
    let scheme = trimmed[..scheme_end].to_ascii_lowercase();
    let after = &trimmed[scheme_end + 3..];
    let auth_end = after
        .find(|c| matches!(c, '/' | '?' | '#'))
        .unwrap_or(after.len());
    let authority = &after[..auth_end];
    if authority.is_empty() {
        return Err(Sm75Error::Vision(format!(
            "blocked remote image URL (SSRF policy): empty authority in '{trimmed}'"
        )));
    }
    if authority
        .bytes()
        .any(|b| b == b'\\' || b == b'@' || b.is_ascii_whitespace() || b < 0x20 || b == 0x7f)
    {
        return Err(Sm75Error::Vision(format!(
            "blocked remote image URL (SSRF policy): unsafe authority in '{trimmed}'"
        )));
    }

    if let Some(rest) = authority.strip_prefix('[') {
        let Some(close_idx) = rest.find(']') else {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): unclosed IPv6 bracket in '{trimmed}'"
            )));
        };
        let inner = &rest[..close_idx];
        let trailing = &rest[close_idx + 1..];
        let port = if trailing.is_empty() {
            None
        } else if let Some(p_str) = trailing.strip_prefix(':') {
            Some(parse_port(p_str, trimmed)?)
        } else {
            return Err(Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): invalid IPv6 authority in '{trimmed}'"
            )));
        };
        let ip = inner.parse::<Ipv6Addr>().map_err(|_| {
            Sm75Error::Vision(format!(
                "blocked remote image URL (SSRF policy): invalid IPv6 literal '{inner}'"
            ))
        })?;
        return Ok((scheme, ip.to_string(), port));
    }

    let (raw_host, port) = match authority.split_once(':') {
        Some((h, p_str)) => {
            if p_str.contains(':') {
                return Err(Sm75Error::Vision(format!(
                    "blocked remote image URL (SSRF policy): invalid host/port in '{trimmed}'"
                )));
            }
            let p = if p_str.is_empty() {
                None
            } else {
                Some(parse_port(p_str, trimmed)?)
            };
            (h, p)
        }
        None => (authority, None),
    };

    let host = raw_host.to_ascii_lowercase();
    let host = host.trim_end_matches('.').to_string();
    Ok((scheme, host, port))
}

fn parse_port(p_str: &str, url: &str) -> Result<u16> {
    if p_str.is_empty() || !p_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Sm75Error::Vision(format!(
            "blocked remote image URL (SSRF policy): invalid port '{p_str}' in '{url}'"
        )));
    }
    p_str.parse::<u16>().map_err(|_| {
        Sm75Error::Vision(format!(
            "blocked remote image URL (SSRF policy): out-of-range port '{p_str}' in '{url}'"
        ))
    })
}

fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return IpAddr::V4(v4);
            }
            let seg = v6.segments();
            // IPv4-compatible `::/96` (excluding `::` and `::1`).
            if seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && seg[5] == 0
                && !v6.is_unspecified()
                && !v6.is_loopback()
            {
                return IpAddr::V4(Ipv4Addr::new(
                    (seg[6] >> 8) as u8,
                    seg[6] as u8,
                    (seg[7] >> 8) as u8,
                    seg[7] as u8,
                ));
            }
            // RFC 2765 IPv4-translated `::ffff:0:0:0/96`.
            if seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0xffff
                && seg[5] == 0
            {
                return IpAddr::V4(Ipv4Addr::new(
                    (seg[6] >> 8) as u8,
                    seg[6] as u8,
                    (seg[7] >> 8) as u8,
                    seg[7] as u8,
                ));
            }
            IpAddr::V6(v6)
        }
        other => other,
    }
}

fn is_cloud_metadata_host(host: &str) -> bool {
    matches!(host, "metadata.google.internal" | "metadata.goog")
        || host.ends_with(".metadata.google.internal")
}

fn is_cloud_metadata_ip(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => v4 == Ipv4Addr::new(169, 254, 169, 254),
        IpAddr::V6(v6) => v6 == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254),
    }
}

fn is_blocked_ip(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_unspecified()
                || o[0] == 0 // 0.0.0.0/8 "this network"
                || (o[0] == 100 && (64..=127).contains(&o[1])) // CGNAT 100.64.0.0/10
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24
                || (o[0] == 192 && o[1] == 0 && o[2] == 2) // TEST-NET-1
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // Benchmarking 198.18.0.0/15
                || (o[0] == 198 && o[1] == 51 && o[2] == 100) // TEST-NET-2
                || (o[0] == 203 && o[1] == 0 && o[2] == 113) // TEST-NET-3
                || o[0] >= 240 // Reserved 240.0.0.0/4
        }
        IpAddr::V6(v6) => {
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg[0] & 0xfe00) == 0xfc00 // ULA fc00::/7
                || (seg[0] & 0xffc0) == 0xfe80 // Link-local fe80::/10
                || (seg[0] == 0x2001 && seg[1] == 0x0db8) // Documentation 2001:db8::/32
                || (seg[0] == 0x0064 && seg[1] == 0xff9b) // NAT64 well-known prefix
        }
    }
}

fn parse_literal_or_obfuscated_ip(host: &str) -> Option<IpAddr> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Some(ip);
    }
    parse_obfuscated_ipv4(host).map(IpAddr::V4)
}

fn parse_inet_aton_part(part: &str) -> Option<u32> {
    if part.is_empty() {
        return None;
    }
    if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        return u32::from_str_radix(hex, 16).ok();
    }
    if part.len() > 1 && part.starts_with('0') && part.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
        return u32::from_str_radix(part, 8).ok();
    }
    if part.bytes().all(|b| b.is_ascii_digit()) {
        return part.parse::<u32>().ok();
    }
    None
}

/// Parse POSIX `inet_aton` non-canonical IPv4 forms (`2130706433`, `0x7f000001`, `127.1`, `0177.0.0.1`).
fn parse_obfuscated_ipv4(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut vals = Vec::with_capacity(parts.len());
    for p in parts {
        vals.push(parse_inet_aton_part(p)?);
    }
    let addr = match vals.as_slice() {
        [a] => *a,
        [a, b] if *a <= 0xff && *b <= 0x00ff_ffff => (a << 24) | b,
        [a, b, c] if *a <= 0xff && *b <= 0xff && *c <= 0xffff => (a << 24) | (b << 16) | c,
        [a, b, c, d] if *a <= 0xff && *b <= 0xff && *c <= 0xff && *d <= 0xff => {
            (a << 24) | (b << 16) | (c << 8) | d
        }
        _ => return None,
    };
    Some(Ipv4Addr::from(addr))
}

fn file_url_authority_is_blocked_ip(trimmed: &str) -> Option<String> {
    let rest = trimmed.get(7..)?;
    if rest.starts_with('/') {
        return None;
    }
    let auth_end = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    if authority.is_empty() || authority.eq_ignore_ascii_case("localhost") {
        return None;
    }
    let clean = authority
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(authority);
    let ip = parse_literal_or_obfuscated_ip(&clean.to_ascii_lowercase())?;
    if is_cloud_metadata_ip(ip) || is_blocked_ip(ip) {
        return Some(format!(
            "blocked remote image URL (SSRF policy): restricted file:// host '{authority}'"
        ));
    }
    None
}

/// Decode a `data:image/<fmt>;base64,...` image with payload size and header dimension caps.
pub fn decode_data_url_image(url: &str) -> Result<DecodedImage> {
    let Some((meta, payload)) = url.split_once(',') else {
        return Err(Sm75Error::Vision(
            "image_url must be a base64 data URL (data:image/...;base64,...)".to_string(),
        ));
    };
    let meta_lower = meta.to_ascii_lowercase();
    let Some(rest) = meta_lower.strip_prefix("data:image/") else {
        return Err(Sm75Error::Vision(format!(
            "unsupported image_url scheme '{meta}'; expected data:image/<fmt>;base64,..."
        )));
    };
    let mut parts = rest.split(';');
    let subtype = parts.next().unwrap_or("").trim();
    let has_base64 = parts.any(|p| p.trim() == "base64");
    if subtype.is_empty() || !has_base64 {
        return Err(Sm75Error::Vision(format!(
            "invalid image_url header '{meta}'; expected data:image/<fmt>;base64,..."
        )));
    }
    if !matches!(
        subtype,
        "png" | "jpeg" | "jpg" | "webp" | "*" | "octet-stream"
    ) {
        return Err(Sm75Error::Vision(format!(
            "unsupported image MIME subtype 'image/{subtype}'; expected png, jpeg, or webp"
        )));
    }
    let raw_bytes = decode_base64(payload)?;
    if raw_bytes.is_empty() {
        return Err(Sm75Error::Vision("empty base64 image payload".to_string()));
    }
    if raw_bytes.len() > MAX_IMAGE_FILE_BYTES_FALLBACK {
        return Err(Sm75Error::Vision(format!(
            "base64 image payload size {} bytes exceeds maximum {MAX_IMAGE_FILE_BYTES_FALLBACK} bytes",
            raw_bytes.len()
        )));
    }
    let (width, height) = validate_sniffed_dimensions(&raw_bytes)?;
    let content_hash = sha256_bytes_digest(&raw_bytes);
    Ok(DecodedImage {
        width,
        height,
        rgb_bytes: raw_bytes,
        content_hash,
    })
}

/// Decode a local image file with size and header dimension caps.
pub fn decode_local_image_file(path: &Path) -> Result<DecodedImage> {
    let meta = std::fs::metadata(path).map_err(|e| {
        Sm75Error::Vision(format!(
            "failed to stat local image file '{}': {e}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(Sm75Error::Vision(format!(
            "local image path '{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() == 0 {
        return Err(Sm75Error::Vision(format!(
            "local image file '{}' is empty",
            path.display()
        )));
    }
    if meta.len() > MAX_IMAGE_FILE_BYTES_FALLBACK as u64 {
        return Err(Sm75Error::Vision(format!(
            "local image file '{}' size {} bytes exceeds maximum {MAX_IMAGE_FILE_BYTES_FALLBACK} bytes",
            path.display(),
            meta.len(),
        )));
    }
    let raw_bytes = std::fs::read(path).map_err(|e| {
        Sm75Error::Vision(format!(
            "failed to read local image file '{}': {e}",
            path.display()
        ))
    })?;
    let (width, height) = validate_sniffed_dimensions(&raw_bytes)?;
    let content_hash = sha256_bytes_digest(&raw_bytes);
    Ok(DecodedImage {
        width,
        height,
        rgb_bytes: raw_bytes,
        content_hash,
    })
}

/// Validate a single image source string against SSRF and URL scheme policies.
pub fn validate_image_source_policy(source: &str, ssrf_policy: &SsrfPolicy) -> Result<()> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(Sm75Error::Vision("empty image_url source".to_string()));
    }
    if trimmed
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        return Ok(());
    }
    if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
    {
        if let Some(msg) = file_url_authority_is_blocked_ip(trimmed) {
            return Err(Sm75Error::Vision(msg));
        }
        return Ok(());
    }
    if let Some(idx) = trimmed.find("://") {
        let scheme = &trimmed[..idx];
        if !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
                ssrf_policy.validate_remote_url(trimmed)?;
            }
            return Err(Sm75Error::Vision(format!(
                "unsupported remote image URL scheme '{scheme}://'; expected data:image/<fmt>;base64,... or local file path"
            )));
        }
    }
    Ok(())
}

/// Validate a single video source string (`data:video/<fmt>;base64,...`, `file://`, or local path)
/// against SSRF, URL scheme, MIME subtype, and 128 MiB base64 payload caps.
pub fn validate_video_source_policy(source: &str, ssrf_policy: &SsrfPolicy) -> Result<()> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(Sm75Error::Vision("empty video source".to_string()));
    }
    if trimmed
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        let Some((meta, payload)) = trimmed.split_once(',') else {
            return Err(Sm75Error::Vision(
                "video data URL must be base64 encoded (data:video/<fmt>;base64,...)".to_string(),
            ));
        };
        let meta_lower = meta.to_ascii_lowercase();
        let Some(rest) = meta_lower.strip_prefix("data:video/") else {
            return Err(Sm75Error::Vision(format!(
                "unsupported video data URL header '{meta}'; expected data:video/<fmt>;base64,..."
            )));
        };
        let mut parts = rest.split(';');
        let subtype = parts.next().unwrap_or("").trim();
        let has_base64 = parts.any(|p| p.trim() == "base64");
        if subtype.is_empty() || !has_base64 {
            return Err(Sm75Error::Vision(format!(
                "invalid video data URL header '{meta}'; expected data:video/<fmt>;base64,..."
            )));
        }
        if !matches!(
            subtype,
            "mp4"
                | "webm"
                | "quicktime"
                | "mov"
                | "x-matroska"
                | "mkv"
                | "x-msvideo"
                | "avi"
                | "mpeg"
                | "octet-stream"
        ) {
            return Err(Sm75Error::Vision(format!(
                "unsupported video MIME subtype 'video/{subtype}'; expected mp4, webm, quicktime/mov, mkv, avi, mpeg, or octet-stream"
            )));
        }
        let clean_len = payload
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .count();
        if clean_len == 0 {
            return Err(Sm75Error::Vision("empty base64 video payload".to_string()));
        }
        let pad = payload
            .trim_end()
            .bytes()
            .rev()
            .take(2)
            .filter(|&b| b == b'=')
            .count();
        let est_bytes = (clean_len.div_ceil(4).saturating_mul(3)).saturating_sub(pad);
        if est_bytes > MAX_VIDEO_FILE_BYTES_FALLBACK {
            return Err(Sm75Error::Vision(format!(
                "base64 video payload size ~{est_bytes} bytes exceeds maximum {MAX_VIDEO_FILE_BYTES_FALLBACK} bytes (128 MiB)"
            )));
        }
        return Ok(());
    }
    if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
    {
        if let Some(msg) = file_url_authority_is_blocked_ip(trimmed) {
            return Err(Sm75Error::Vision(msg));
        }
        return Ok(());
    }
    if let Some(idx) = trimmed.find("://") {
        let scheme = &trimmed[..idx];
        if !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
                ssrf_policy.validate_remote_url(trimmed)?;
            }
            return Err(Sm75Error::Vision(format!(
                "unsupported remote video URL scheme '{scheme}://'; expected data:video/<fmt>;base64,... or local file path"
            )));
        }
    }
    Ok(())
}

/// Validate a frame-list video by checking every frame source through `validate_image_source_policy`.
pub fn validate_video_frame_list_policy(frames: &[String], ssrf_policy: &SsrfPolicy) -> Result<()> {
    if frames.is_empty() {
        return Err(Sm75Error::Vision(
            "video frame list is empty; at least 1 frame is required".to_string(),
        ));
    }
    for (idx, frame) in frames.iter().enumerate() {
        validate_image_source_policy(frame, ssrf_policy)
            .map_err(|e| Sm75Error::Vision(format!("video frame[{idx}]: {e}")))?;
    }
    Ok(())
}

fn uniform_subsample_indices(total: usize, max_frames: usize) -> Vec<usize> {
    if total <= max_frames {
        return (0..total).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    let last = (total - 1) as f64;
    let denom = (max_frames - 1) as f64;
    (0..max_frames)
        .map(|i| ((i as f64) * last / denom).round() as usize)
        .collect()
}

fn compute_fallback_video_hash(frames: &[DecodedImage], timestamps_sec: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-vision-video-v1:");
    hasher.update((frames.len() as u64).to_le_bytes());
    for (idx, frame) in frames.iter().enumerate() {
        hasher.update(frame.width.to_le_bytes());
        hasher.update(frame.height.to_le_bytes());
        hasher.update(frame.content_hash);
        let ts = timestamps_sec.get(idx).copied().unwrap_or(0.0);
        let bits = if ts == 0.0 {
            0.0f32.to_bits()
        } else {
            ts.to_bits()
        };
        hasher.update(bits.to_le_bytes());
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize());
    out
}

/// Lightweight fallback video decoder used by standalone mock executors (`EchoMockExecutor`)
/// without requiring `sm75-vision` or `ffmpeg` subprocesses.
pub fn decode_fallback_video_source_with_policy(
    source: &VideoInputSource,
    fps: f32,
    max_frames: u32,
    ssrf_policy: &SsrfPolicy,
) -> Result<DecodedVideo> {
    if !fps.is_finite() || fps <= 0.0 || fps > 60.0 {
        return Err(Sm75Error::Vision(format!(
            "invalid video fps {fps}: must be finite and in (0.0, 60.0]"
        )));
    }
    if max_frames == 0 || max_frames > sm75_core::config::MAX_CONFIG_VIDEO_FRAMES {
        return Err(Sm75Error::Vision(format!(
            "invalid video max_frames {max_frames}: must be in [1, {}]",
            sm75_core::config::MAX_CONFIG_VIDEO_FRAMES
        )));
    }
    let eff_fps = fps.max(0.25);
    match source {
        VideoInputSource::FrameList(items) => {
            validate_video_frame_list_policy(items, ssrf_policy)?;
            let selected = uniform_subsample_indices(items.len(), max_frames as usize);
            let mut frames = Vec::with_capacity(selected.len());
            let mut timestamps_sec = Vec::with_capacity(selected.len());
            for (out_idx, orig_idx) in selected.into_iter().enumerate() {
                let img = decode_fallback_image_source_with_policy(&items[orig_idx], ssrf_policy)
                    .map_err(|e| {
                        Sm75Error::Vision(format!(
                            "video frame[{out_idx}] (source index {orig_idx}): {e}"
                        ))
                    })?;
                frames.push(img);
                timestamps_sec.push((orig_idx as f32) / eff_fps);
            }
            let content_hash = compute_fallback_video_hash(&frames, &timestamps_sec);
            Ok(DecodedVideo {
                frames,
                timestamps_sec,
                fps: eff_fps,
                content_hash,
            })
        }
        VideoInputSource::DataUrlOrPath(raw) => {
            let trimmed = raw.trim();
            validate_video_source_policy(trimmed, ssrf_policy)?;
            let raw_bytes = if trimmed
                .get(..5)
                .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
            {
                let (_, payload) = trimmed.split_once(',').ok_or_else(|| {
                    Sm75Error::Vision(
                        "video data URL must be base64 encoded (data:video/<fmt>;base64,...)"
                            .to_string(),
                    )
                })?;
                let bytes = decode_base64(payload)?;
                if bytes.is_empty() {
                    return Err(Sm75Error::Vision("empty base64 video payload".to_string()));
                }
                if bytes.len() > MAX_VIDEO_FILE_BYTES_FALLBACK {
                    return Err(Sm75Error::Vision(format!(
                        "base64 video payload size {} bytes exceeds maximum {MAX_VIDEO_FILE_BYTES_FALLBACK} bytes (128 MiB)",
                        bytes.len()
                    )));
                }
                bytes
            } else {
                let path = if trimmed
                    .get(..7)
                    .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
                {
                    parse_file_url_to_path(trimmed)?
                } else {
                    PathBuf::from(trimmed)
                };
                let meta = std::fs::metadata(&path).map_err(|e| {
                    Sm75Error::Vision(format!(
                        "failed to stat local video file '{}': {e}",
                        path.display()
                    ))
                })?;
                if !meta.is_file() {
                    return Err(Sm75Error::Vision(format!(
                        "local video path '{}' is not a regular file",
                        path.display()
                    )));
                }
                if meta.len() == 0 {
                    return Err(Sm75Error::Vision(format!(
                        "local video file '{}' is empty",
                        path.display()
                    )));
                }
                if meta.len() > MAX_VIDEO_FILE_BYTES_FALLBACK as u64 {
                    return Err(Sm75Error::Vision(format!(
                        "local video file '{}' size {} bytes exceeds maximum {MAX_VIDEO_FILE_BYTES_FALLBACK} bytes (128 MiB)",
                        path.display(),
                        meta.len(),
                    )));
                }
                std::fs::read(&path).map_err(|e| {
                    Sm75Error::Vision(format!(
                        "failed to read local video file '{}': {e}",
                        path.display()
                    ))
                })?
            };
            let content_hash = sha256_bytes_digest(&raw_bytes);
            let frame0 = DecodedImage {
                width: 32,
                height: 32,
                rgb_bytes: vec![0u8; 32 * 32 * 3],
                content_hash,
            };
            let frame1 = frame0.clone();
            Ok(DecodedVideo {
                frames: vec![frame0, frame1],
                timestamps_sec: vec![0.0, 1.0 / eff_fps],
                fps: eff_fps,
                content_hash,
            })
        }
    }
}

/// Synchronously decode fallback video sources using default strict SSRF policy.
pub fn decode_fallback_video_sources(
    sources: &[VideoInputSource],
    fps: f32,
    max_frames: u32,
) -> Result<Vec<DecodedVideo>> {
    let policy = SsrfPolicy::strict();
    let mut out = Vec::with_capacity(sources.len());
    for (idx, src) in sources.iter().enumerate() {
        let vid = decode_fallback_video_source_with_policy(src, fps, max_frames, &policy)
            .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
        out.push(vid);
    }
    Ok(out)
}

/// Synchronously decode a `data:` URL, `file://` URL, or local path using default strict SSRF policy.
pub fn decode_fallback_image_source(source: &str) -> Result<DecodedImage> {
    decode_fallback_image_source_with_policy(source, &SsrfPolicy::strict())
}

/// Synchronously decode a `data:` URL, `file://` URL, or local path using `ssrf_policy`.
pub fn decode_fallback_image_source_with_policy(
    source: &str,
    ssrf_policy: &SsrfPolicy,
) -> Result<DecodedImage> {
    let trimmed = source.trim();
    validate_image_source_policy(trimmed, ssrf_policy)?;
    if trimmed
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        return decode_data_url_image(trimmed);
    }
    if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
    {
        let path = parse_file_url_to_path(trimmed)?;
        return decode_local_image_file(&path);
    }
    decode_local_image_file(Path::new(trimmed))
}

/// Synchronously decode up to `limit` fallback image sources using default strict SSRF policy.
pub fn decode_fallback_image_sources(
    sources: &[&str],
    limit: usize,
) -> Result<(Vec<DecodedImage>, Vec<[u8; 32]>)> {
    decode_fallback_image_sources_with_policy(sources, limit, &SsrfPolicy::strict())
}

/// Synchronously decode up to `limit` fallback image sources with an explicit `SsrfPolicy`.
pub fn decode_fallback_image_sources_with_policy(
    sources: &[&str],
    limit: usize,
    ssrf_policy: &SsrfPolicy,
) -> Result<(Vec<DecodedImage>, Vec<[u8; 32]>)> {
    if sources.len() > limit {
        return Err(Sm75Error::InvalidConfig(format!(
            "request contains {} images, exceeding max_images_per_prompt={limit}",
            sources.len()
        )));
    }
    let mut images = Vec::with_capacity(sources.len());
    let mut hashes = Vec::with_capacity(sources.len());
    for (idx, src) in sources.iter().enumerate() {
        let img = decode_fallback_image_source_with_policy(src, ssrf_policy)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
        hashes.push(img.content_hash);
        images.push(img);
    }
    Ok((images, hashes))
}

/// Bounded async decode pool backed by `tokio::sync::Semaphore` + `spawn_blocking`.
///
/// Permits are moved into each blocking closure so cancelled HTTP requests cannot release a
/// permit early and spawn unbounded background image-decode threads.
#[derive(Debug, Clone)]
pub struct MediaDecodePool {
    semaphore: Arc<Semaphore>,
    max_concurrent: usize,
    ssrf_policy: SsrfPolicy,
}

impl Default for MediaDecodePool {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CONCURRENT_IMAGE_DECODES, SsrfPolicy::strict())
    }
}

impl MediaDecodePool {
    pub fn new(max_concurrent: usize, ssrf_policy: SsrfPolicy) -> Self {
        let cap = max_concurrent.max(1);
        Self {
            semaphore: Arc::new(Semaphore::new(cap)),
            max_concurrent: cap,
            ssrf_policy,
        }
    }

    /// Construct a pool from `SM75_IMAGE_DECODE_CONCURRENCY` (default 8) and `SM75_IMAGE_ALLOWED_HOSTS`.
    pub fn from_env() -> Self {
        let max_concurrent = std::env::var(ENV_IMAGE_DECODE_CONCURRENCY)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_MAX_CONCURRENT_IMAGE_DECODES);
        Self::new(max_concurrent, SsrfPolicy::from_env())
    }

    /// Construct a pool directly from `Sm75Config` (preferring `effective_tuning.image_decode_concurrency`
    /// and `effective_tuning.image_allowed_hosts` before falling back to process env vars).
    pub fn from_config(cfg: &sm75_core::Sm75Config) -> Self {
        let max_concurrent = if let Some(eff) = cfg.effective_tuning.as_ref() {
            eff.image_decode_concurrency.max(1)
        } else if cfg.tuning.image_decode_concurrency != DEFAULT_MAX_CONCURRENT_IMAGE_DECODES {
            cfg.tuning.image_decode_concurrency.max(1)
        } else if cfg.image_decode_concurrency != DEFAULT_MAX_CONCURRENT_IMAGE_DECODES {
            cfg.image_decode_concurrency.max(1)
        } else {
            std::env::var(ENV_IMAGE_DECODE_CONCURRENCY)
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or(DEFAULT_MAX_CONCURRENT_IMAGE_DECODES)
        };
        let ssrf_policy = cfg
            .effective_tuning
            .as_ref()
            .and_then(|e| e.image_allowed_hosts.as_deref())
            .or(cfg.tuning.image_allowed_hosts.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(SsrfPolicy::from_allowlist_str)
            .unwrap_or_else(SsrfPolicy::from_env);
        Self::new(max_concurrent, ssrf_policy)
    }

    pub fn max_concurrent(&self) -> usize {
        self.max_concurrent
    }

    pub fn available_permits(&self) -> usize {
        self.semaphore.available_permits()
    }

    pub fn ssrf_policy(&self) -> &SsrfPolicy {
        &self.ssrf_policy
    }

    pub fn validate_remote_url(&self, url: &str) -> Result<()> {
        self.ssrf_policy.validate_remote_url(url)
    }

    pub fn validate_source_policy(&self, source: &str) -> Result<()> {
        validate_image_source_policy(source, &self.ssrf_policy)
    }

    pub fn validate_video_source_policy(&self, source: &str) -> Result<()> {
        validate_video_source_policy(source, &self.ssrf_policy)
    }

    pub fn validate_video_frame_list_policy(&self, frames: &[String]) -> Result<()> {
        validate_video_frame_list_policy(frames, &self.ssrf_policy)
    }

    /// Execute one blocking media job gated by a single semaphore permit.
    pub async fn run_blocking<T, F>(&self, job: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.run_blocking_with_permits(1, job).await
    }

    /// Execute a blocking batch media job gated by `requested_permits` (clamped to pool capacity).
    pub async fn run_blocking_with_permits<T, F>(
        &self,
        requested_permits: usize,
        job: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        let count = requested_permits.clamp(1, self.max_concurrent) as u32;
        let permit = Arc::clone(&self.semaphore)
            .acquire_many_owned(count)
            .await
            .map_err(|_| Sm75Error::Internal("image decode pool closed".to_string()))?;
        tokio::task::spawn_blocking(move || {
            let _guard = permit;
            job()
        })
        .await
        .map_err(|e| Sm75Error::Internal(format!("image decode task failed: {e}")))?
    }

    /// Decode a single image source asynchronously under the pool's semaphore.
    pub async fn decode_single_source(&self, source: String) -> Result<DecodedImage> {
        let policy = self.ssrf_policy.clone();
        self.run_blocking(move || decode_fallback_image_source_with_policy(&source, &policy))
            .await
    }

    /// Decode up to `limit` image sources concurrently (1 semaphore permit per image, order-preserving).
    pub async fn decode_sources_concurrent(
        &self,
        sources: Vec<String>,
        limit: usize,
    ) -> Result<(Vec<DecodedImage>, Vec<[u8; 32]>)> {
        if sources.len() > limit {
            return Err(Sm75Error::InvalidConfig(format!(
                "request contains {} images, exceeding max_images_per_prompt={limit}",
                sources.len()
            )));
        }
        let mut futs = Vec::with_capacity(sources.len());
        for (idx, src) in sources.into_iter().enumerate() {
            let pool = self.clone();
            futs.push(async move {
                pool.decode_single_source(src)
                    .await
                    .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))
            });
        }
        let images = futures::future::try_join_all(futs).await?;
        let hashes = images.iter().map(|img| img.content_hash).collect();
        Ok((images, hashes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn sniff_supports_png_jpeg_webp_and_gif_headers() {
        // PNG 640x480
        let mut png = vec![0u8; 24];
        png[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&640u32.to_be_bytes());
        png[20..24].copy_from_slice(&480u32.to_be_bytes());
        assert_eq!(sniff_image_info(&png), Some((DetectedImageFormat::Png, 640, 480)));
        assert_eq!(sniff_image_dimensions(&png), (640, 480));

        // GIF89a 320x240
        let mut gif = vec![0u8; 10];
        gif[0..6].copy_from_slice(b"GIF89a");
        gif[6..8].copy_from_slice(&320u16.to_le_bytes());
        gif[8..10].copy_from_slice(&240u16.to_le_bytes());
        assert_eq!(sniff_image_info(&gif), Some((DetectedImageFormat::Gif, 320, 240)));
        assert_eq!(sniff_image_dimensions(&gif), (320, 240));

        // JPEG SOF0 1024x768 after an APP0 segment
        let jpeg: Vec<u8> = vec![
            0xff, 0xd8, // SOI
            0xff, 0xe0, 0x00, 0x04, 0x00, 0x00, // APP0 len=4
            0xff, 0xc0, 0x00, 0x0b, 0x08, // SOF0 len=11, precision=8
            0x03, 0x00, // height=768
            0x04, 0x00, // width=1024
            0x03, 0x01, 0x11, 0x00,
        ];
        assert_eq!(sniff_image_info(&jpeg), Some((DetectedImageFormat::Jpeg, 1024, 768)));
        assert_eq!(sniff_image_dimensions(&jpeg), (1024, 768));

        // WebP VP8X 800x600 (stored as dim - 1 in 24-bit LE)
        let mut webp_x = vec![0u8; 30];
        webp_x[0..4].copy_from_slice(b"RIFF");
        webp_x[8..12].copy_from_slice(b"WEBP");
        webp_x[12..16].copy_from_slice(b"VP8X");
        let wm1 = 799u32.to_le_bytes();
        let hm1 = 599u32.to_le_bytes();
        webp_x[24..27].copy_from_slice(&wm1[..3]);
        webp_x[27..30].copy_from_slice(&hm1[..3]);
        assert_eq!(sniff_image_info(&webp_x), Some((DetectedImageFormat::WebP, 800, 600)));

        // WebP VP8 lossy 512x256
        let mut webp_lossy = vec![0u8; 30];
        webp_lossy[0..4].copy_from_slice(b"RIFF");
        webp_lossy[8..12].copy_from_slice(b"WEBP");
        webp_lossy[12..16].copy_from_slice(b"VP8 ");
        webp_lossy[23..26].copy_from_slice(&[0x9d, 0x01, 0x2a]);
        webp_lossy[26..28].copy_from_slice(&512u16.to_le_bytes());
        webp_lossy[28..30].copy_from_slice(&256u16.to_le_bytes());
        assert_eq!(sniff_image_info(&webp_lossy), Some((DetectedImageFormat::WebP, 512, 256)));

        // WebP VP8L lossless 300x150
        let mut webp_lossless = vec![0u8; 25];
        webp_lossless[0..4].copy_from_slice(b"RIFF");
        webp_lossless[8..12].copy_from_slice(b"WEBP");
        webp_lossless[12..16].copy_from_slice(b"VP8L");
        webp_lossless[20] = 0x2f;
        let bits: u32 = (300 - 1) | ((150 - 1) << 14);
        webp_lossless[21..25].copy_from_slice(&bits.to_le_bytes());
        assert_eq!(
            sniff_image_info(&webp_lossless),
            Some((DetectedImageFormat::WebP, 300, 150))
        );

        // Bomb dimensions rejected during sniffing validation.
        let mut bomb = vec![0u8; 24];
        bomb[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        bomb[12..16].copy_from_slice(b"IHDR");
        bomb[16..20].copy_from_slice(&10_000u32.to_be_bytes());
        bomb[20..24].copy_from_slice(&10_000u32.to_be_bytes());
        assert!(validate_sniffed_dimensions(&bomb).is_err());

        // Unknown header falls back safely.
        assert_eq!(sniff_image_info(b"not-an-image"), None);
        assert_eq!(sniff_image_dimensions(b"not-an-image"), (1, 1));
    }

    #[test]
    fn ssrf_policy_blocks_private_loopback_metadata_and_obfuscated_ips() {
        let strict = SsrfPolicy::strict();
        let blocked_urls = [
            "http://127.0.0.1/a.png",
            "http://127.1/a.png",
            "http://2130706433/a.png",
            "http://0x7f000001/a.png",
            "http://0177.0.0.1/a.png",
            "http://localhost:8080/a.png",
            "http://sub.localhost/a.png",
            "http://0.0.0.0/a.png",
            "http://10.0.0.5/a.png",
            "http://172.16.0.1/a.png",
            "http://192.168.1.1/a.png",
            "http://100.64.0.1/a.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/a.png",
            "http://[::127.0.0.1]/a.png",
            "http://[::10.0.0.1]/a.png",
            "http://[::169.254.169.254]/latest/meta-data/",
            "http://[::ffff:127.0.0.1]/a.png",
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            "http://[::ffff:0:127.0.0.1]/a.png",
            "http://[::ffff:0:192.168.1.1]/a.png",
            "http://[::ffff:0:169.254.169.254]/latest/meta-data/",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://[fe80::1]/a.png",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://metadata.goog/",
            "https://evil.com@127.0.0.1/a.png",
            "https://evil.com\\@127.0.0.1/a.png",
            "http://svc.internal/a.png",
        ];
        for url in blocked_urls {
            let err = strict.validate_remote_url(url).expect_err(url);
            assert!(
                err.to_string().contains("SSRF policy"),
                "expected SSRF policy rejection for {url}, got: {err}"
            );
        }

        // Public host passes SSRF policy (gateway then rejects unsupported scheme cleanly).
        assert!(strict.validate_remote_url("https://example.com/test.png").is_ok());
        let scheme_err = validate_image_source_policy("https://example.com/test.png", &strict).unwrap_err();
        assert!(scheme_err.to_string().contains("unsupported remote image URL scheme"));

        // Allowlist overrides private host/suffix, but metadata requires exact match.
        let allow = SsrfPolicy::from_allowlist_str("10.20.30.22, .corp.example, 169.254.169.254");
        assert!(allow.validate_remote_url("http://10.20.30.22:8080/img.png").is_ok());
        assert!(allow.validate_remote_url("https://cdn.corp.example/img.png").is_ok());
        assert!(allow.validate_remote_url("http://169.254.169.254/ok").is_ok());
        assert!(allow.validate_remote_url("http://10.20.30.23/img.png").is_err());

        // Wildcard suffix must NOT unlock cloud metadata hostnames.
        let wild_meta = SsrfPolicy::from_allowlist_str(".google.internal");
        assert!(wild_meta.validate_remote_url("http://metadata.google.internal/").is_err());

        // normalize_ip extracts IPv4-mapped, IPv4-compatible, and RFC 2765 translated addresses,
        // while keeping `::` and `::1` as IPv6.
        assert_eq!(normalize_ip("::".parse().unwrap()), "::".parse::<IpAddr>().unwrap());
        assert_eq!(normalize_ip("::1".parse().unwrap()), "::1".parse::<IpAddr>().unwrap());
        assert_eq!(
            normalize_ip("::127.0.0.1".parse().unwrap()),
            "127.0.0.1".parse::<IpAddr>().unwrap()
        );
        assert_eq!(
            normalize_ip("::ffff:0:169.254.169.254".parse().unwrap()),
            "169.254.169.254".parse::<IpAddr>().unwrap()
        );
        assert_eq!(
            normalize_ip("::ffff:10.0.0.1".parse().unwrap()),
            "10.0.0.1".parse::<IpAddr>().unwrap()
        );
        assert!(strict.validate_remote_url("http://[::8.8.8.8]/img.png").is_ok());
        assert!(strict.validate_remote_url("http://[::ffff:0:8.8.8.8]/img.png").is_ok());

        // file:// with restricted IP authority is blocked; normal local/Chinese paths pass policy.
        assert!(validate_image_source_policy("file://169.254.169.254/meta", &strict).is_err());
        assert!(validate_image_source_policy("file://测试/图片.png", &strict).is_ok());
        assert!(validate_image_source_policy("data:image/png;base64,AA==", &strict).is_ok());
    }

    #[tokio::test]
    async fn media_decode_pool_enforces_semaphore_concurrency_cap() {
        let pool = MediaDecodePool::new(2, SsrfPolicy::strict());
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..8 {
            let p = pool.clone();
            let a = Arc::clone(&active);
            let pk = Arc::clone(&peak);
            handles.push(tokio::spawn(async move {
                p.run_blocking(move || {
                    let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
                    pk.fetch_max(cur, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(15));
                    a.fetch_sub(1, Ordering::SeqCst);
                    Ok::<_, Sm75Error>(())
                })
                .await
            }));
        }
        for h in handles {
            h.await.unwrap().unwrap();
        }
        assert!(peak.load(Ordering::SeqCst) <= 2);
        assert_eq!(pool.available_permits(), 2);
    }

    #[test]
    fn video_source_policy_enforces_ssrf_mime_and_128_mib_cap() {
        let strict = SsrfPolicy::strict();
        // Valid video data URL MIME types
        for subtype in [
            "mp4",
            "webm",
            "quicktime",
            "mov",
            "x-matroska",
            "mkv",
            "x-msvideo",
            "avi",
            "mpeg",
            "octet-stream",
        ] {
            let url = format!("data:video/{subtype};base64,AAAA");
            assert!(
                validate_video_source_policy(&url, &strict).is_ok(),
                "expected allowed video/{subtype}"
            );
        }
        // Invalid MIME subtype rejected
        assert!(validate_video_source_policy("data:video/flv;base64,AAAA", &strict).is_err());
        assert!(validate_video_source_policy("data:image/png;base64,AAAA", &strict).is_err());

        // SSRF private/metadata URLs rejected with SSRF policy
        let ssrf_err =
            validate_video_source_policy("http://169.254.169.254/clip.mp4", &strict).unwrap_err();
        assert!(ssrf_err.to_string().contains("SSRF policy"));
        let rem_err =
            validate_video_source_policy("https://example.com/clip.mp4", &strict).unwrap_err();
        assert!(rem_err
            .to_string()
            .contains("unsupported remote video URL scheme"));

        // Local path and file:// pass (non-restricted authority)
        assert!(validate_video_source_policy("/tmp/demo.mp4", &strict).is_ok());
        assert!(validate_video_source_policy("file:///tmp/demo.mp4", &strict).is_ok());
        assert!(validate_video_source_policy("file://169.254.169.254/clip.mp4", &strict).is_err());

        // Frame-list validation checks every frame against image SSRF policy
        assert!(validate_video_frame_list_policy(&[], &strict).is_err());
        assert!(validate_video_frame_list_policy(
            &["data:image/png;base64,AA==".to_string()],
            &strict
        )
        .is_ok());
        let frame_ssrf = validate_video_frame_list_policy(
            &[
                "data:image/png;base64,AA==".to_string(),
                "http://127.0.0.1/secret.png".to_string(),
            ],
            &strict,
        )
        .unwrap_err();
        assert!(frame_ssrf.to_string().contains("SSRF policy"));
    }
}
