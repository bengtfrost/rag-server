use std::path::Path;

pub fn extract_text_from_file(file_path: &str, encoding: Option<&str>) -> anyhow::Result<String> {
    let path = Path::new(file_path);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    if ext == "pdf" {
        extract_pdf(file_path)
    } else {
        let bytes = std::fs::read(file_path)?;
        decode_bytes(&bytes, encoding)
    }
}

/// Decode a text file honoring the requested encoding.
///
/// Supported (case-insensitive): `utf-8`/`utf8` (default), `latin1` /
/// `latin-1` / `iso-8859-1` / `iso8859-1`, `utf-16` / `utf16` (BOM
/// sniffed, little-endian fallback), `utf-16le` / `utf16le`,
/// `utf-16be` / `utf16be`. A leading BOM is stripped.
fn decode_bytes(bytes: &[u8], encoding: Option<&str>) -> anyhow::Result<String> {
    let enc = encoding.unwrap_or("utf-8").trim().to_ascii_lowercase();
    match enc.as_str() {
        "" | "utf-8" | "utf8" => {
            let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
            String::from_utf8(bytes.to_vec())
                .map_err(|e| anyhow::anyhow!("File is not valid UTF-8: {e}"))
        }
        "latin1" | "latin-1" | "iso-8859-1" | "iso8859-1" => {
            Ok(bytes.iter().map(|&b| char::from(b)).collect())
        }
        "utf-16" | "utf16" => {
            if bytes.starts_with(&[0xFE, 0xFF]) {
                decode_utf16(&bytes[2..], true)
            } else if bytes.starts_with(&[0xFF, 0xFE]) {
                decode_utf16(&bytes[2..], false)
            } else {
                decode_utf16(bytes, false)
            }
        }
        "utf-16le" | "utf16le" => {
            decode_utf16(bytes.strip_prefix(&[0xFF, 0xFE]).unwrap_or(bytes), false)
        }
        "utf-16be" | "utf16be" => {
            decode_utf16(bytes.strip_prefix(&[0xFE, 0xFF]).unwrap_or(bytes), true)
        }
        other => anyhow::bail!(
            "Unsupported encoding '{other}'. Supported: utf-8, latin1/iso-8859-1, utf-16, utf-16le, utf-16be"
        ),
    }
}

fn decode_utf16(bytes: &[u8], big_endian: bool) -> anyhow::Result<String> {
    if bytes.len() % 2 != 0 {
        anyhow::bail!("Invalid UTF-16 input: odd byte length ({})", bytes.len());
    }
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| {
            if big_endian {
                u16::from_be_bytes(pair)
            } else {
                u16::from_le_bytes(pair)
            }
        })
        .collect();
    let units = match units.first() {
        Some(0xFEFF) => &units[1..],
        _ => &units[..],
    };
    String::from_utf16(units).map_err(|e| anyhow::anyhow!("Invalid UTF-16 input: {e}"))
}

fn extract_pdf(file_path: &str) -> anyhow::Result<String> {
    use pdf_extract::extract_text;
    let text = extract_text(file_path)?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::decode_bytes;

    #[test]
    fn decodes_utf8_and_strips_bom() {
        let bytes = [0xEF, 0xBB, 0xBF, b'h', b'i'];
        assert_eq!(decode_bytes(&bytes, None).unwrap(), "hi");
        assert_eq!(decode_bytes(&bytes, Some("UTF-8")).unwrap(), "hi");
    }

    #[test]
    fn decodes_latin1() {
        // "café" in ISO-8859-1: 0xE9 is é.
        let bytes = b"caf\xE9";
        assert_eq!(decode_bytes(bytes, Some("latin1")).unwrap(), "café");
        assert_eq!(decode_bytes(bytes, Some("iso-8859-1")).unwrap(), "café");
    }

    #[test]
    fn decodes_utf16_variants() {
        let text = "hi\u{00e9}";
        let mut le = vec![0xFF, 0xFE];
        for u in text.encode_utf16() {
            le.extend_from_slice(&u.to_le_bytes());
        }
        assert_eq!(decode_bytes(&le, Some("utf-16")).unwrap(), text);
        assert_eq!(decode_bytes(&le, Some("utf-16le")).unwrap(), text);
        assert_eq!(decode_bytes(&le[2..], Some("utf-16le")).unwrap(), text);

        let mut be = vec![0xFE, 0xFF];
        for u in text.encode_utf16() {
            be.extend_from_slice(&u.to_be_bytes());
        }
        assert_eq!(decode_bytes(&be, Some("utf-16")).unwrap(), text);
        assert_eq!(decode_bytes(&be, Some("utf-16be")).unwrap(), text);
    }

    #[test]
    fn rejects_invalid_utf8_and_odd_utf16_and_unknown_encoding() {
        assert!(decode_bytes(&[0xFF, 0xFE, 0x00], None).is_err());
        assert!(decode_bytes(&[0x00], Some("utf-16le")).is_err());
        assert!(decode_bytes(b"x", Some("ebcdic")).is_err());
    }
}
