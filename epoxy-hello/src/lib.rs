//! TLS-identity shaping for the epoxy stack.
//!
//! Maps a caller [`HelloIdentity`] to the frozen browser ClientHello
//! profiles that live inside the lyrebird-patched vendored rustls
//! (`rustls::client::browser_profiles`). All wire data is owned by that
//! single patched copy: this crate only maps identities, it carries no
//! profile bytes of its own.

use rustls::client::{browser_profiles, ClientHelloProfile};

/// The client identity an embedding engine claims on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelloIdentity {
	/// Stock rustls ClientHello: shaping off, no cert compression.
	Native,
	/// Brave (Chromium 158) wire shape, GREASE bookends, GREASE ECH.
	Brave,
	/// Firefox 160 wire shape, no GREASE, GREASE ECH.
	Firefox,
}

/// The frozen ClientHello profile for `identity`.
///
/// `None` for [`HelloIdentity::Native`] (stock handshake).
pub fn profile(identity: HelloIdentity) -> Option<&'static ClientHelloProfile> {
	match identity {
		HelloIdentity::Native => None,
		HelloIdentity::Brave => Some(browser_profiles::brave()),
		HelloIdentity::Firefox => Some(browser_profiles::firefox()),
	}
}

/// The cert-decompression algorithms `identity` advertises, in its wire
/// order. Empty for [`HelloIdentity::Native`].
pub fn cert_decompressors(
	identity: HelloIdentity,
) -> Vec<&'static dyn rustls::compress::CertDecompressor> {
	match identity {
		HelloIdentity::Native => Vec::new(),
		HelloIdentity::Brave => {
			browser_profiles::cert_decompressors(browser_profiles::BRAVE_COMPRESSION)
		}
		HelloIdentity::Firefox => {
			browser_profiles::cert_decompressors(browser_profiles::FIREFOX_COMPRESSION)
		}
	}
}

/// ALPN protocols `identity` offers, in wire order. Empty for
/// [`HelloIdentity::Native`] so callers keep their own choice.
pub fn alpn(identity: HelloIdentity) -> Vec<Vec<u8>> {
	match identity {
		HelloIdentity::Native => Vec::new(),
		_ => browser_profiles::alpn(),
	}
}

#[cfg(test)]
mod tests {
	use std::sync::Arc;

	use super::*;

	#[test]
	fn native_is_unshaped() {
		assert!(profile(HelloIdentity::Native).is_none());
		assert!(cert_decompressors(HelloIdentity::Native).is_empty());
		assert!(alpn(HelloIdentity::Native).is_empty());
	}

	#[test]
	fn brave_profile_is_the_captured_shape() {
		let p = profile(HelloIdentity::Brave).expect("brave profile");
		assert!(p.grease, "brave sends GREASE bookends");
		assert_eq!(p.cipher_suites.len(), 15, "captured cipher list");
		assert_eq!(p.signature_schemes.len(), 11, "captured sig list");
	}

	#[test]
	fn firefox_profile_is_the_captured_shape() {
		let p = profile(HelloIdentity::Firefox).expect("firefox profile");
		assert!(!p.grease, "firefox sends no GREASE");
		assert_eq!(p.signature_schemes.len(), 11, "captured sig list");
	}

	#[test]
	fn cert_compression_lists_match_profiles() {
		assert_eq!(
			cert_decompressors(HelloIdentity::Brave).len(),
			1,
			"brave: brotli only"
		);
		assert_eq!(
			cert_decompressors(HelloIdentity::Firefox).len(),
			2,
			"firefox: zlib + brotli"
		);
	}

	#[test]
	fn alpn_lists_browser_order() {
		assert_eq!(
			alpn(HelloIdentity::Brave),
			vec![b"h2".to_vec(), b"http/1.1".to_vec()]
		);
	}

	fn parse_client_hello_key_shares(wire: &[u8]) -> (Vec<u8>, Vec<u16>) {
		let mut hs = Vec::new();
		let mut pos = 0;
		while pos + 5 <= wire.len() {
			let ct = wire[pos];
			let len = usize::from(u16::from_be_bytes([wire[pos + 3], wire[pos + 4]]));
			pos += 5;
			if ct == 0x16 {
				hs.extend_from_slice(&wire[pos..pos + len]);
			}
			pos += len;
		}
		assert_eq!(hs[0], 0x01, "expected ClientHello handshake message");
		let mut i = 4 + 2 + 32; // handshake header + legacy_version + random
		let sid_len = usize::from(hs[i]);
		i += 1;
		let sid = hs[i..i + sid_len].to_vec();
		i += sid_len;
		let cs_len = usize::from(u16::from_be_bytes([hs[i], hs[i + 1]]));
		i += 2 + cs_len;
		let cm_len = usize::from(hs[i]);
		i += 1 + cm_len;
		let exts_len = usize::from(u16::from_be_bytes([hs[i], hs[i + 1]]));
		i += 2;
		let exts_end = i + exts_len;
		let mut shares = Vec::new();
		while i + 4 <= exts_end {
			let ext_type = u16::from_be_bytes([hs[i], hs[i + 1]]);
			let ext_len = usize::from(u16::from_be_bytes([hs[i + 2], hs[i + 3]]));
			i += 4;
			if ext_type == 0x0033 {
				let list_len = usize::from(u16::from_be_bytes([hs[i], hs[i + 1]]));
				let mut j = i + 2;
				let list_end = j + list_len;
				while j + 4 <= list_end {
					let group = u16::from_be_bytes([hs[j], hs[j + 1]]);
					let key_len = usize::from(u16::from_be_bytes([hs[j + 2], hs[j + 3]]));
					shares.push(group);
					j += 4 + key_len;
				}
			}
			i += ext_len;
		}
		(sid, shares)
	}

	fn build_hrr_record(session_id: &[u8], selected_group: u16) -> Vec<u8> {
		const HRR_RANDOM: [u8; 32] = [
			0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11, 0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65,
			0xb8, 0x91, 0xc2, 0xa2, 0x11, 0x16, 0x7a, 0xbb, 0x8c, 0x5e, 0x07, 0x9e, 0x09, 0xe2,
			0xc8, 0xa8, 0x33, 0x9c,
		];
		let mut body = Vec::new();
		body.extend_from_slice(&[0x03, 0x03]); // legacy_version TLS 1.2
		body.extend_from_slice(&HRR_RANDOM);
		body.push(u8::try_from(session_id.len()).expect("sid len"));
		body.extend_from_slice(session_id);
		body.extend_from_slice(&[0x13, 0x01]); // TLS_AES_128_GCM_SHA256
		body.push(0x00); // legacy_compression_method
		body.extend_from_slice(&[0x00, 0x0c]); // extensions length (12 bytes)
		body.extend_from_slice(&[0x00, 0x2b, 0x00, 0x02, 0x03, 0x04]); // supported_versions: TLS 1.3
		body.extend_from_slice(&[0x00, 0x33, 0x00, 0x02]); // key_share
		body.extend_from_slice(&selected_group.to_be_bytes());

		let body_len = u16::try_from(body.len()).expect("hrr body len").to_be_bytes();
		let mut hs = Vec::with_capacity(4 + body.len());
		hs.extend_from_slice(&[0x02, 0x00, body_len[0], body_len[1]]);
		hs.extend_from_slice(&body);

		let hs_len = u16::try_from(hs.len()).expect("hrr hs len").to_be_bytes();
		let mut rec = Vec::with_capacity(5 + hs.len());
		rec.extend_from_slice(&[0x16, 0x03, 0x03, hs_len[0], hs_len[1]]);
		rec.extend_from_slice(&hs);
		rec
	}

	#[test]
	fn brave_hrr_client_hello_2_omits_grease_key_share() {
		let provider = Arc::new(rustls::crypto::ring::default_provider());
		let config = rustls::ClientConfig::builder_with_provider(provider)
			.with_protocol_versions(&[&rustls::version::TLS13])
			.expect("tls13")
			.with_root_certificates(rustls::RootCertStore::empty())
			.with_no_client_auth()
			.with_client_hello_profile(profile(HelloIdentity::Brave).expect("brave profile"));

		let name = rustls::pki_types::ServerName::try_from("outlook.com").expect("server name");
		let mut conn =
			rustls::ClientConnection::new(Arc::new(config), name).expect("client connection");

		let mut ch1_wire = Vec::new();
		while conn.wants_write() {
			conn.write_tls(&mut ch1_wire).expect("write ch1");
		}
		let (sid, ch1_shares) = parse_client_hello_key_shares(&ch1_wire);
		assert!(
			ch1_shares.len() >= 2,
			"CH1 must offer GREASE + real key_share, got {ch1_shares:x?}"
		);
		assert_eq!(
			ch1_shares[0] & 0x0f0f,
			0x0a0a,
			"CH1 first key_share must be GREASE, got {:04x}",
			ch1_shares[0]
		);

		let secp384r1: u16 = 0x0018;
		let hrr = build_hrr_record(&sid, secp384r1);
		let mut rd = &hrr[..];
		conn.read_tls(&mut rd).expect("read hrr");
		conn.process_new_packets().expect("process hrr");

		let mut ch2_wire = Vec::new();
		while conn.wants_write() {
			conn.write_tls(&mut ch2_wire).expect("write ch2");
		}
		let (_sid2, ch2_shares) = parse_client_hello_key_shares(&ch2_wire);
		assert_eq!(
			ch2_shares,
			vec![secp384r1],
			"CH2 after HRR must contain only the selected key_share (RFC 8446 4.2.8)"
		);
	}
}
