"""Student implementation of specification §§5-7. Supplied methods are stubs.

What this file is for
---------------------
This is your protocol core: the `Client` class whose interface is fixed by
handout §3. Everything cryptographic in JMessage happens here: fingerprints,
the HELLO/REPLY/FINISH handshake with suite negotiation and REJECT, the key
schedule, record protection for both suites, receipts and resend requests.

Where it sits
-------------

      client.py / your UI          tests (testing.Network)
              \\                       /
               Runtime.call(...)  or direct calls
                         |
                         v
      +---------------- Client (this file) ----------------+
      |  inputs:  start_handshake, send_text, receive,     |
      |           fingerprint, check_timeouts, ...         |
      |  outputs: self.emit({"type": "send" | "established"|
      |           | "message" | "receipt" | "warning"      |
      |           | "error", ...})                         |
      +----------------------------------------------------+
           |  uses                          |  uses
      jmessage_support/messages.py      cryptography (library primitives)
      jmessage_support/codec.py         padding.py (your Part 0 functions)

    You never touch HTTP, JSON, base64, threads or the terminal: the driver
    does that. You receive decoded bytes and emit events.

How to use this skeleton
------------------------
The sections below are in the order we suggest you build them. Each one says
which spec sections it implements, what goes in and comes out, what must be
true afterwards, and which row of the "What counts as explained" table in
AGENTS.md it belongs to (that table lists what you should be able to say
about each review-critical region before, or instead of, asking an agent to
write it). Every method still raises NotImplementedError or does nothing;
replacing those bodies, and adding whatever helper functions, classes and
state you need, is the assignment.

    1. State                    __init__                        §6.9
    2. Fingerprint              fingerprint                     §5
    3. Handshake as initiator   start_handshake (+ REPLY,       §§6.3, 6.5, 6.6, 6.8
                                FINISH, REJECT in receive)
    4. Handshake as responder   receive (HELLO, FINISH)         §§6.2, 6.4, 6.5, 6.6
    5. Key schedule             (your helpers)                  §6.7
    6. Records                  send_text (+ DATA in receive)   §§6.9, 7.1, 7.2
    7. Control messages         (RECEIPT, RESEND in receive)    §7.3
    8. Timeouts and robustness  check_timeouts, reset_peer_trust, Appendix B
                                transport_failed

A suggested route: get sections 1-6 working for JM1 only (`--jm1-only`, and
`run_checks.py review_eligible`), then add JM2, then section 7, then 8.

Rules that apply everywhere
---------------------------
* Malformed or unexpected peer input is discarded or reported as the spec
  says; it must never escape `receive` as an exception (handout §3). The
  supplied parsers raise `DecodeError` for structural errors; catch it.
* Emit events in processing order, and finish cryptographic processing before
  emitting an event that exposes plaintext (handout §3).
* `emit` of a "send" event returns only after the transport accepted it, and
  raises if delivery failed or is uncertain (handout §3, spec §4.6). It never
  calls back into your Client.
* Use library implementations of every primitive and a CSPRNG for keys, sids
  and IVs (spec §2). Do not implement ML-KEM, X25519, Ed25519, AES, HMAC or
  HKDF yourself (handout §3).
* Use the constants and encoders in `jmessage_support.messages` rather than
  writing magic numbers.
"""


import hashlib
import hmac
import os
import re

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, mlkem, x25519
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from jmessage_support import messages as m
from jmessage_support.codec import DecodeError, decode_text, encode_text, str8, u8, u16, u64
from jmessage_support.transport import PeerKeyUnavailable
from padding import pkcs7_pad, pkcs7_unpad

_USERNAME = re.compile(r"[a-z0-9_]{1,32}")
_HANDSHAKE_TIMEOUT = 60.0
_PENDING_REPLY, _PENDING_FINISH, _ESTABLISHED = "pending-reply", "pending-finish", "established"


class _Session:
    """Per-sid state (spec 6.9): pending handshake or established session."""

    def __init__(self, sid, peer, role, state, started):
        self.sid, self.peer, self.role, self.state, self.started = sid, peer, role, state, started
        self.suite = None
        self.peer_pk = None          # pinned Ed25519 public key bytes (section 5)
        self.hello = None            # exact HELLO bytes
        self.reply = None            # exact full REPLY bytes
        self.x_priv = None           # ephemeral X25519 private key (initiator, pending-reply)
        self.dk = None               # ML-KEM private key (initiator, pending-reply)
        self.offered_jm2 = False
        self.retry_used = False      # fallback budget of the original attempt
        self.send_key = self.recv_key = None   # JM2: key; JM1: (enc, mac)
        self.send_seq = self.recv_seq = 0
        self.sent_cache = {}         # seq -> exact DATA body
        self.resent = set()
        self.receipts = set()
        self.order = 0               # establishment order


class Client:
    """The handout 3 protocol-core interface. One instance per local account."""

    def __init__(self, username, identity_private_key, lookup_peer_key, emit, now,
                 *, jm1_only=False):
        self.username = username
        self.identity_private_key = identity_private_key
        self.lookup_peer_key = lookup_peer_key
        self.emit = emit
        self.now = now
        self.jm1_only = jm1_only
        self._sk = ed25519.Ed25519PrivateKey.from_private_bytes(bytes(identity_private_key))
        self._pk = self._sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self._sessions = {}          # sid -> _Session (pending and established)
        self._retired = set()        # sids never to be reused
        self._queue = {}             # peer -> [text, ...]
        self._latest = {}            # peer -> sid of most recently established session
        self._counter = 0

    # ----- small helpers -----------------------------------------------------

    def _event(self, type_, peer=None, **kw):
        ev = {"type": type_, "peer": peer}
        ev.update(kw)
        self.emit(ev)

    def _error(self, peer, message):
        self._event("error", peer, message=message)

    def _send(self, peer, body):
        self.emit({"type": "send", "to": peer, "body": body})

    def _in_use(self, sid):
        return sid in self._sessions or sid in self._retired

    def _retire(self, sid):
        self._sessions.pop(sid, None)
        self._retired.add(sid)

    def _new_sid(self):
        while True:
            sid = os.urandom(m.SID_LEN)
            if not self._in_use(sid):
                return sid

    def _fail_queue(self, peer, reason):
        """Report a failed handshake and hand queued text back as unsent."""
        for text in self._queue.pop(peer, []):
            self._error(peer, f"{reason}; unsent text: {text!r}")

    def _pending_with(self, peer):
        return any(s.peer == peer and s.state != _ESTABLISHED for s in self._sessions.values())

    @staticmethod
    def _import_ed25519(raw):
        return ed25519.Ed25519PublicKey.from_public_bytes(bytes(raw))

    @staticmethod
    def _transcript(label, initiator, responder, hello, reply):
        return hashlib.sha256(label + str8(initiator) + str8(responder) + hello + reply).digest()

    def _derive(self, suite, initiator, responder, hello, reply, dh, ss_pq, role):
        """Section 6.7 key schedule; returns (send_key, recv_key) for our role."""
        th = self._transcript(b"JMessage-2026 keys", initiator, responder, hello, reply)
        ikm = ss_pq + dh if suite == m.JM2 else dh
        length = 64 if suite == m.JM2 else 96
        okm = HKDF(algorithm=hashes.SHA256(), length=length, salt=th,
                   info=b"JMessage-2026 " + u16(suite)).derive(ikm)
        if suite == m.JM2:
            k_ir, k_ri = okm[:32], okm[32:]
        else:
            k_ir, k_ri = (okm[0:16], okm[16:48]), (okm[48:64], okm[64:96])
        return (k_ir, k_ri) if role == "I" else (k_ri, k_ir)

    @staticmethod
    def _dh(priv, pub_bytes):
        """X25519 with the section 2 all-zero check; raises ValueError on failure."""
        shared = priv.exchange(x25519.X25519PublicKey.from_public_bytes(bytes(pub_bytes)))
        if shared == bytes(32):
            raise ValueError("all-zero X25519 shared secret")
        return shared

    # ----- fingerprint (section 5) ---------------------------------------------

    def fingerprint(self, peer=None):
        pk = self._pk if peer is None else self.lookup_peer_key(peer)
        digest = hashlib.sha256(b"JMessage-2026 fingerprint" + bytes(pk)).digest()[:10]
        return " ".join(f"{b:02X}" for b in digest)

    # ----- initiator: start (section 6.3) ---------------------------------------

    def start_handshake(self, peer):
        try:
            pk = self.lookup_peer_key(peer)
            self._import_ed25519(pk)
        except (PeerKeyUnavailable, ValueError) as exc:
            self._error(peer, f"no usable identity key for {peer}: {exc}")
            self._fail_queue(peer, "handshake not started")
            return
        self._begin(peer, pk, jm1_only=self.jm1_only, retry_used=False)

    def _begin(self, peer, pk, *, jm1_only, retry_used):
        sid = self._new_sid()
        x_priv = x25519.X25519PrivateKey.generate()
        x_pub = x_priv.public_key().public_bytes(serialization.Encoding.Raw,
                                                 serialization.PublicFormat.Raw)
        suites = (m.JM1,) if jm1_only else (m.JM2, m.JM1)
        dk, ek = None, b""
        if not jm1_only:
            dk = mlkem.MLKEM768PrivateKey.generate()
            ek = dk.public_key().public_bytes_raw()
        s = _Session(sid, peer, "I", _PENDING_REPLY, self.now())
        s.peer_pk, s.x_priv, s.dk = bytes(pk), x_priv, dk
        s.offered_jm2 = not jm1_only
        s.retry_used = retry_used or jm1_only   # a JM1-only attempt has no fallback left
        s.hello = m.encode_hello(sid, suites, x_pub, ek)
        self._sessions[sid] = s
        try:
            self._send(peer, s.hello)
        except Exception:
            self._retire(sid)
            raise

    # ----- receive (sections 6.2, 6.4, 6.9) ---------------------------------------

    def receive(self, sender, recipient, body):
        if not (isinstance(sender, str) and isinstance(recipient, str)
                and _USERNAME.fullmatch(sender) and _USERNAME.fullmatch(recipient)):
            return
        if recipient != self.username or sender == self.username:
            return
        self.check_timeouts()
        try:
            kind = m.message_type(body)
            if kind == m.T_HELLO:
                self._on_hello(sender, body)
            elif kind == m.T_REPLY:
                self._on_reply(sender, body)
            elif kind == m.T_FINISH:
                self._on_finish(sender, body)
            elif kind == m.T_REJECT:
                self._on_reject(sender, body)
            elif kind == m.T_DATA:
                self._on_data(sender, body)
            elif kind in (m.T_RECEIPT, m.T_RESEND):
                self._on_control(sender, body)
        except DecodeError:
            return

    # ----- responder: HELLO (section 6.4) -------------------------------------------

    def _reject(self, peer, sid, reason):
        sig = self._sk.sign(b"JMessage-2026 reject" + sid + u8(reason) + str8(peer))
        self._retire(sid)
        self._send(peer, m.encode_reject(sid, reason, sig))

    def _on_hello(self, sender, body):
        h = m.parse_hello(body)                                  # step 1
        if self._in_use(h.sid):
            return
        suite = next((s for s in m.PREFERENCE if s in h.suites), None)   # step 2
        if suite is None:
            return self._reject(sender, h.sid, m.REASON_NO_COMMON_SUITE)
        ss_pq = ct = b""
        if suite == m.JM2:                                       # step 3
            try:
                if len(h.ek) != m.MLKEM_EK_LEN:
                    raise ValueError("bad ek length")
                ss_pq, ct = mlkem.MLKEM768PublicKey.from_public_bytes(bytes(h.ek)).encapsulate()
            except Exception:
                return self._reject(sender, h.sid, m.REASON_HYBRID_INVALID)
        try:                                                     # step 4
            pk = self.lookup_peer_key(sender)
            self._import_ed25519(pk)
        except (PeerKeyUnavailable, ValueError) as exc:
            self._retire(h.sid)
            return self._error(sender, f"no usable identity key for {sender}: {exc}")
        try:                                                     # step 5
            x_priv = x25519.X25519PrivateKey.generate()
            x_pub = x_priv.public_key().public_bytes(serialization.Encoding.Raw,
                                                     serialization.PublicFormat.Raw)
            dh = self._dh(x_priv, h.x_pub)
            core = m.encode_reply_core(h.sid, suite, x_pub, bytes(ct))
            th_r = self._transcript(b"JMessage-2026 TH-R", sender, self.username, body, core)
            sig = self._sk.sign(b"JMessage-2026 responder" + th_r)
            reply = core + sig
            send_key, recv_key = self._derive(suite, sender, self.username, body, reply,
                                              dh, bytes(ss_pq), "R")
        except Exception as exc:
            self._retire(h.sid)
            return self._error(sender, f"handshake with {sender} failed: {exc}")
        s = _Session(h.sid, sender, "R", _PENDING_FINISH, self.now())
        s.suite, s.peer_pk, s.hello, s.reply = suite, bytes(pk), bytes(body), reply
        s.send_key, s.recv_key = send_key, recv_key
        self._sessions[h.sid] = s
        try:
            self._send(sender, reply)
        except Exception:
            self._retire(h.sid)
            raise

    # ----- initiator: REPLY (section 6.5) ---------------------------------------------

    def _pending(self, sid, sender, state):
        s = self._sessions.get(sid)
        if s is None or s.state != state or s.peer != sender:
            return None
        return s

    def _abort(self, s, message):
        self._retire(s.sid)
        self._error(s.peer, message)
        self._fail_queue(s.peer, message)

    def _on_reply(self, sender, body):
        r = m.parse_reply(body)
        s = self._pending(r.sid, sender, _PENDING_REPLY)
        if s is None:
            return
        offered = (m.JM2, m.JM1) if s.offered_jm2 else (m.JM1,)
        if r.suite not in offered or len(r.ct) != (m.MLKEM_CT_LEN if r.suite == m.JM2 else 0):
            return self._abort(s, "REPLY has unacceptable suite or ciphertext")
        try:
            th_r = self._transcript(b"JMessage-2026 TH-R", self.username, sender, s.hello, r.core)
            self._import_ed25519(s.peer_pk).verify(r.sig, b"JMessage-2026 responder" + th_r)
            dh = self._dh(s.x_priv, r.x_pub)
            ss_pq = s.dk.decapsulate(bytes(r.ct)) if r.suite == m.JM2 else b""
            send_key, recv_key = self._derive(r.suite, self.username, sender, s.hello, body,
                                              dh, bytes(ss_pq), "I")
            th_i = self._transcript(b"JMessage-2026 TH-I", self.username, sender, s.hello, body)
            sig_i = self._sk.sign(b"JMessage-2026 initiator" + th_i)
        except InvalidSignature:
            return self._abort(s, "REPLY signature invalid")
        except Exception as exc:
            return self._abort(s, f"handshake failed: {exc}")
        s.suite, s.reply, s.send_key, s.recv_key = r.suite, bytes(body), send_key, recv_key
        s.x_priv = s.dk = None
        try:
            self._send(sender, m.encode_finish(s.sid, sig_i))
        except Exception:
            self._retire(s.sid)
            raise
        self._establish(s)

    def _establish(self, s):
        self._counter += 1
        s.state, s.order, s.started = _ESTABLISHED, self._counter, self.now()
        self._latest[s.peer] = s.sid
        self._event("established", s.peer, sid=s.sid, suite=s.suite)
        for text in self._queue.pop(s.peer, []):
            self._send_data(s, text)

    # ----- responder: FINISH (section 6.6) -----------------------------------------------

    def _on_finish(self, sender, body):
        f = m.parse_finish(body)
        s = self._pending(f.sid, sender, _PENDING_FINISH)
        if s is None:
            return
        try:
            th_i = self._transcript(b"JMessage-2026 TH-I", sender, self.username, s.hello, s.reply)
            self._import_ed25519(s.peer_pk).verify(f.sig, b"JMessage-2026 initiator" + th_i)
        except InvalidSignature:
            return self._abort(s, "FINISH signature invalid")
        self._establish(s)

    # ----- REJECT (section 6.8) -------------------------------------------------------------

    def _on_reject(self, sender, body):
        j = m.parse_reject(body)
        s = self._pending(j.sid, sender, _PENDING_REPLY)
        if s is None:
            return
        try:
            self._import_ed25519(s.peer_pk).verify(
                j.sig, b"JMessage-2026 reject" + s.sid + u8(j.reason) + str8(self.username))
        except InvalidSignature:
            return                      # forged REJECT: ignore, handshake stays pending
        self._retire(s.sid)
        if j.reason == m.REASON_HYBRID_INVALID and not s.retry_used:
            return self._begin(sender, s.peer_pk, jm1_only=True, retry_used=True)
        self._error(sender, f"handshake rejected (reason {j.reason})")
        self._fail_queue(sender, "handshake rejected")

    # ----- records (section 7) -------------------------------------------------------------------

    def send_text(self, peer, text):
        try:
            encode_text(text)
        except (UnicodeError, ValueError) as exc:
            return self._error(peer, f"cannot send text: {exc}")
        sid = self._latest.get(peer)
        if sid is not None:
            return self._send_data(self._sessions[sid], text)
        self._queue.setdefault(peer, []).append(text)
        if not self._pending_with(peer):
            self.start_handshake(peer)

    def _send_data(self, s, text):
        raw = encode_text(text)
        seq = s.send_seq
        if seq >= 2 ** 64:
            return self._error(s.peer, "sequence counter exhausted; start a new session")
        s.send_seq += 1
        aad_seq = u64(seq)
        if s.suite == m.JM2:
            protected = AESGCM(s.send_key).encrypt(bytes(4) + aad_seq, raw, s.sid + aad_seq)
        else:
            enc, mac = s.send_key
            tag = hmac.new(mac, s.sid + aad_seq + raw, hashlib.sha256).digest()
            iv = os.urandom(16)
            c = Cipher(algorithms.AES(enc), modes.CBC(iv)).encryptor()
            protected = iv + c.update(pkcs7_pad(raw + tag, 16)) + c.finalize()
        body = m.encode_data(s.sid, seq, protected)
        s.sent_cache[seq] = body
        self._send(s.peer, body)

    def _on_data(self, sender, body):
        d = m.parse_data(body)
        s = self._sessions.get(d.sid)
        if s is None or s.state != _ESTABLISHED or s.peer != sender or d.seq != s.recv_seq:
            return
        p = d.protected
        aad_seq = u64(d.seq)
        plaintext = None
        if s.suite == m.JM2:
            if len(p) < 16:
                return
            try:
                plaintext = AESGCM(s.recv_key).decrypt(bytes(4) + aad_seq, p, s.sid + aad_seq)
            except Exception:
                plaintext = None
        else:
            if len(p) < 32 or len(p) % 16:
                return
            enc, mac = s.recv_key
            dec = Cipher(algorithms.AES(enc), modes.CBC(p[:16])).decryptor()
            try:
                padded = dec.update(p[16:]) + dec.finalize()
                unpadded = pkcs7_unpad(padded, 16)
            except ValueError:
                return                  # malformed padding: silent discard
            if len(unpadded) >= 32:
                text, tag = unpadded[:-32], unpadded[-32:]
                good = hmac.new(mac, s.sid + aad_seq + text, hashlib.sha256).digest()
                if hmac.compare_digest(tag, good):
                    plaintext = text
        if plaintext is None:           # step 5: authentication failure
            return self._send(sender, m.encode_control(m.T_RESEND, s.sid, d.seq))
        s.recv_seq += 1                 # step 4
        self._send(sender, m.encode_control(m.T_RECEIPT, s.sid, d.seq))
        try:
            text = decode_text(plaintext)
        except DecodeError:
            return self._error(sender, "authenticated record is not valid text")
        self._event("message", sender, sid=s.sid, seq=d.seq, text=text)

    def _on_control(self, sender, body):
        c = m.parse_control(body)
        s = self._sessions.get(c.sid)
        if s is None or s.state != _ESTABLISHED or s.peer != sender or c.seq >= s.send_seq:
            return
        if c.kind == m.T_RECEIPT:
            if c.seq not in s.receipts:
                s.receipts.add(c.seq)
                self._event("receipt", sender, sid=s.sid, seq=c.seq)
            return
        cached = s.sent_cache.get(c.seq)
        if cached is not None and c.seq not in s.resent:
            s.resent.add(c.seq)
            self._send(sender, cached)  # exact cached bytes, no new sequence number
        else:
            self._event("warning", sender, message=f"peer requested RESEND of seq {c.seq}")

    # ----- optional robustness (Appendix B) ---------------------------------------------------------

    def check_timeouts(self):
        now = self.now()
        for s in list(self._sessions.values()):
            if s.state != _ESTABLISHED and now - s.started >= _HANDSHAKE_TIMEOUT:
                self._abort(s, "handshake timed out")

    def reset_peer_trust(self, peer):
        pass

    def transport_failed(self, peer=None):
        pass
