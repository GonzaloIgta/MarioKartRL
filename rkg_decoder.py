"""
Mario Kart Wii (.rkg) Ghost File Decoder & 40-Action Quantizer.

Supports both Yaz1-compressed and uncompressed .rkg files (e.g. downloaded from
https://www.chadsoft.co.uk/time-trials/original-track-leaderboards.html).

Usage:
    python rkg_decoder.py --inspect ghosts/luigi_circuit.rkg
"""
import argparse
import os
import struct
from collections import Counter
from typing import Dict, List, Tuple

STICK_X_VALUES = [-1.0, -0.4, 0.0, 0.4, 1.0]


def decompress_yaz(src: bytes) -> bytes:
    """Decompress Nintendo Yaz0 / Yaz1 binary stream."""
    if len(src) < 16 or src[:4] not in (b"Yaz0", b"Yaz1"):
        raise ValueError(f"Expected Yaz0/Yaz1 magic, got {src[:4]!r}")

    uncompressed_size = struct.unpack_from(">I", src, 4)[0]
    out = bytearray()
    pos = 16
    src_len = len(src)

    while len(out) < uncompressed_size and pos < src_len:
        code_byte = src[pos]
        pos += 1
        for bit in range(7, -1, -1):
            if len(out) >= uncompressed_size or pos >= src_len:
                break
            if (code_byte >> bit) & 1:
                # Direct literal byte
                out.append(src[pos])
                pos += 1
            else:
                # Back-reference copy
                if pos + 1 >= src_len:
                    break
                b1 = src[pos]
                b2 = src[pos + 1]
                pos += 2
                dist = (((b1 & 0x0F) << 8) | b2) + 1
                nibble = (b1 >> 4) & 0x0F
                if nibble == 0:
                    if pos >= src_len:
                        break
                    length = src[pos] + 0x12
                    pos += 1
                else:
                    length = nibble + 2
                start = len(out) - dist
                if start < 0:
                    raise ValueError(f"Invalid Yaz back-reference dist={dist} at out_len={len(out)}")
                for i in range(length):
                    out.append(out[start + i])
                    if len(out) >= uncompressed_size:
                        break

    return bytes(out)


def _expand_rle_bytes(data: bytes, offset: int, count: int) -> Tuple[List[int], int]:
    """Expand `count` 2-byte (value, duration_u8) entries."""
    frames: List[int] = []
    for _ in range(count):
        if offset + 2 > len(data):
            break
        val = data[offset]
        dur = data[offset + 1]
        offset += 2
        if dur > 0:
            frames.extend([val] * dur)
    return frames, offset


def _expand_rle_tricks(data: bytes, offset: int, count: int) -> Tuple[List[int], int]:
    """Expand `count` 2-byte trick entries: high nibble = trick dir (0..4), low 12 bits = duration."""
    frames: List[int] = []
    for _ in range(count):
        if offset + 2 > len(data):
            break
        b0 = data[offset]
        b1 = data[offset + 1]
        offset += 2
        trick_dir = (b0 >> 4) & 0x07
        dur = ((b0 & 0x0F) << 8) | b1
        if dur > 0:
            frames.extend([trick_dir] * dur)
    return frames, offset


def parse_rkg(path: str, swap_stick_nibbles: bool = False) -> Dict:
    """
    Parse a Mario Kart Wii .rkg ghost file into metadata and frame-by-frame inputs.

    Returns dict with keys:
      - track_id: int (Luigi Circuit = 0x08)
      - time_ms: int
      - compressed: bool
      - n_frames: int
      - frames: list of dicts {a, drift_r, item_l, stick_x, stick_y, trick_up, trick_raw}
    """
    raw = open(path, "rb").read()
    if len(raw) < 0x8C or raw[:4] != b"RKGD":
        raise ValueError(f"Not a valid Mario Kart Wii .rkg file (missing RKGD magic): {path}")

    # Packed 24-bit finish time at 0x04..0x06 (7b min, 7b sec, 10b ms)
    t24 = (raw[4] << 16) | (raw[5] << 8) | raw[6]
    minutes = (t24 >> 17) & 0x7F
    seconds = (t24 >> 10) & 0x7F
    millis = t24 & 0x3FF
    time_ms = (minutes * 60 + seconds) * 1000 + millis

    # Track ID (bits 2..7 of byte 0x07)
    track_id = (raw[7] >> 2) & 0x3F

    # Detect Yaz1 compression (header bit 0x08 at 0x0C, or direct Yaz1 magic at 0x8C)
    header_compressed = bool(raw[0x0C] & 0x08)
    has_yaz_at_8c = raw[0x8C:0x90] in (b"Yaz1", b"Yaz0")
    compressed = header_compressed or has_yaz_at_8c

    if compressed:
        comp_len = struct.unpack_from(">I", raw, 0x88)[0]
        yaz_stream = raw[0x8C:0x8C + comp_len] if (0x8C + comp_len <= len(raw)) else raw[0x8C:]
        input_data = decompress_yaz(yaz_stream)
    else:
        input_data = raw[0x88:]

    if len(input_data) < 8:
        raise ValueError("Decompressed RKG input data is too short (<8 bytes)")

    face_count, dir_count, trick_count, _pad = struct.unpack_from(">HHHH", input_data, 0)
    off = 8
    face_frames, off = _expand_rle_bytes(input_data, off, face_count)
    dir_frames, off = _expand_rle_bytes(input_data, off, dir_count)
    trick_frames, off = _expand_rle_tricks(input_data, off, trick_count)

    n_frames = max(len(face_frames), len(dir_frames), len(trick_frames))
    # Pad shorter streams with neutral values
    if len(face_frames) < n_frames:
        face_frames.extend([0] * (n_frames - len(face_frames)))
    if len(dir_frames) < n_frames:
        dir_frames.extend([0x77] * (n_frames - len(dir_frames)))
    if len(trick_frames) < n_frames:
        trick_frames.extend([0] * (n_frames - len(trick_frames)))

    frames = []
    for f, d, tr in zip(face_frames, dir_frames, trick_frames):
        hi = (d >> 4) & 0x0F
        lo = d & 0x0F
        horiz, vert = (lo, hi) if swap_stick_nibbles else (hi, lo)
        # Map 0..14 (center=7) -> [-1.0, +1.0]
        stick_x = max(-1.0, min(1.0, (horiz - 7) / 7.0))
        stick_y = max(-1.0, min(1.0, (vert - 7) / 7.0))
        frames.append({
            "a": bool(f & 0x01),
            "drift_r": bool(f & 0x02),
            "item_l": bool(f & 0x04),
            "stick_x": stick_x,
            "stick_y": stick_y,
            "trick_up": (tr == 1),
            "trick_raw": tr,
        })

    return {
        "path": path,
        "track_id": track_id,
        "time_str": f"{minutes:02d}:{seconds:02d}.{millis:03d}",
        "time_ms": time_ms,
        "compressed": compressed,
        "face_count": face_count,
        "dir_count": dir_count,
        "trick_count": trick_count,
        "n_frames": n_frames,
        "frames": frames,
    }


def encode_action_40(stick_x: float, r_flag: bool, up_flag: bool, l_flag: bool) -> int:
    """Quantize continuous stick_x and booleans into the repo's 40 discrete actions (0..39)."""
    stick_idx = min(range(len(STICK_X_VALUES)), key=lambda i: abs(STICK_X_VALUES[i] - stick_x))
    return (stick_idx * 8) + (int(bool(r_flag)) * 4) + (int(bool(up_flag)) * 2) + int(bool(l_flag))


def rkg_to_step_actions(parsed: Dict, frameskip: int = 4, skip_frames: int = 0, countdown_frames: int = 240) -> List[int]:
    """
    Convert frame-by-frame RKG inputs into a sequence of 40-discrete actions (1 per `frameskip` frames).
    Uses mean StickX over the chunk, majority vote for R (drift), and any-frame OR for brief taps
    like Up (wheelie/trick) and L (item) so short inputs are never dropped.
    During the first `countdown_frames` (stage == 1), encodes the RKG's `A` button into the L bit
    so DolphinScript's countdown action table executes the ghost's exact rocket start boost!
    """
    frames = parsed["frames"][skip_frames:]
    actions: List[int] = []
    for i in range(0, len(frames), frameskip):
        chunk = frames[i:i + frameskip]
        if not chunk:
            break
        avg_x = sum(c["stick_x"] for c in chunk) / len(chunk)
        r_on = sum(1 for c in chunk if c["drift_r"]) >= (len(chunk) + 1) // 2
        up_on = any(c["trick_up"] for c in chunk)
        in_countdown = (i + skip_frames) < countdown_frames
        if in_countdown:
            l_on = sum(1 for c in chunk if c["a"]) >= (len(chunk) + 1) // 2
        else:
            l_on = any(c["item_l"] for c in chunk)
        actions.append(encode_action_40(avg_x, r_on, up_on, l_on))
    return actions


def main():
    parser = argparse.ArgumentParser(description="Inspect a Mario Kart Wii .rkg ghost file.")
    parser.add_argument("--inspect", required=True, type=str, help="Path to .rkg file")
    parser.add_argument("--swap_nibbles", action="store_true", help="Swap StickX/StickY nibbles if needed")
    args = parser.parse_args()

    parsed = parse_rkg(args.inspect, swap_stick_nibbles=args.swap_nibbles)
    actions = rkg_to_step_actions(parsed, frameskip=4)
    n = max(1, parsed["n_frames"])
    r_pct = 100.0 * sum(1 for f in parsed["frames"] if f["drift_r"]) / n
    up_pct = 100.0 * sum(1 for f in parsed["frames"] if f["trick_up"]) / n
    l_pct = 100.0 * sum(1 for f in parsed["frames"] if f["item_l"]) / n
    x_var = sum(f["stick_x"] ** 2 for f in parsed["frames"]) / n
    y_var = sum(f["stick_y"] ** 2 for f in parsed["frames"]) / n

    print(f"File:       {os.path.basename(args.inspect)}")
    print(f"Track ID:   0x{parsed['track_id']:02X} ({'Luigi Circuit OK!' if parsed['track_id'] == 0x08 else 'NOT Luigi Circuit'})")
    print(f"Time:       {parsed['time_str']} ({parsed['n_frames']} frames = {parsed['n_frames']/60.0:.1f}s -> {len(actions)} steps)")
    print(f"Compressed: {parsed['compressed']} (runs: face={parsed['face_count']}, dir={parsed['dir_count']}, trick={parsed['trick_count']})")
    print(f"Buttons:    R(drift)={r_pct:.1f}% | Up(wheelie/trick)={up_pct:.1f}% | L(item)={l_pct:.1f}%")
    print(f"Stick RMS²: X={x_var:.3f} | Y={y_var:.3f}")
    if y_var > x_var * 2.0 and not args.swap_nibbles:
        print("[WARN] StickY variance >> StickX variance; try re-running with --swap_nibbles!")
    top5 = Counter(actions).most_common(5)
    print(f"Top 5 quantized actions (0..39): {top5}")


if __name__ == "__main__":
    main()
