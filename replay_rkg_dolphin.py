r"""
Frame-exact 60 FPS Mario Kart Wii .rkg Replay & BC Dataset Recorder (runs directly inside Dolphin).

Step 1: Automatically calibrates the exact pre-countdown frame delay (and StickX sign) on Ghost #1
        so the replay stays synced to the exact frame of Mario Kart Wii's Time Trial countdown.
Step 2: Replays all .rkg ghosts in `ghosts/` at exact 60 FPS continuous inputs while capturing
        140x75 grayscale 4-frame stacks and saving quantized 0..39 action labels to `ghosts/bc_dataset.npz`.

Run from PowerShell:
    .\dolphin0\Dolphin.exe --no-python-subinterpreters --script "C:\Users\Usuario\Desktop\MarioKartRL\replay_rkg_dolphin.py" --exec="C:\Users\Usuario\Desktop\MarioKartRL\game\mkw.rvz"
"""
import inspect
import os
import sys
from pathlib import Path

script_dir = Path(os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe()))))
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

shared_site = script_dir / "shared_site.txt"
if shared_site.exists():
    sp = shared_site.read_text(encoding="utf-8").strip()
    if sp and sp not in sys.path:
        sys.path.append(sp)
venv_site = script_dir / ".venv" / "Lib" / "site-packages"
if venv_site.exists() and str(venv_site) not in sys.path:
    sys.path.append(str(venv_site))

import glob
import numpy as np
from PIL import Image
from dolphin import event, memory, savestate, controller

from rkg_decoder import parse_rkg, encode_action_40

GHOSTS_DIR = script_dir / "ghosts"
SAVESTATE_PATH = GHOSTS_DIR / "tt_start.s01"
OUT_NPZ = GHOSTS_DIR / "bc_dataset.npz"
LOG_PATH = GHOSTS_DIR / "replay_log.txt"

WINDOW_X = 140
WINDOW_Y = 75
FRAMESTACK = 4
# Match DolphinScript.py's exact effective logic frames per step:
# DolphinScript runs 3x frameadvance() + 1x framedrawn() (framedrawn renders the
# current frame without advancing game logic), so each RL step = 3 logic frames.
FRAMESKIP = 3
RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR

BASE_GC = {
    "Left": False, "Right": False, "Down": False, "Up": False,
    "Z": False, "R": False, "L": False, "A": False, "B": False,
    "X": False, "Y": False, "Start": False,
    "StickX": 0.0, "StickY": 0.0, "CStickX": 0.0, "CStickY": 0.0,
    "TriggerLeft": 0.0, "TriggerRight": 0.0,
    "AnalogA": 0.0, "AnalogB": 0.0, "Connected": True,
}

current_buttons = BASE_GC.copy()


def _apply_cb():
    controller.set_gc_buttons(0, current_buttons)


def log(msg: str):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def resolve_addr(base, offsets):
    cur = memory.read_u32(base)
    val_addr = cur
    for off in offsets:
        val_addr = cur + off
        cur = memory.read_u32(val_addr)
    return val_addr


def process_frame(width, height, data):
    img = Image.frombytes("RGB", (width, height), data, "raw")
    img = img.convert("L").resize((WINDOW_X, WINDOW_Y), RESAMPLE)
    return np.asarray(img, dtype=np.uint8)


def rkg_frame_to_gc(fr, invert_x: bool = False):
    d = BASE_GC.copy()
    d["A"] = bool(fr["a"])
    d["R"] = bool(fr["drift_r"])
    d["L"] = bool(fr["item_l"])
    tr = int(fr.get("trick_raw", 0))
    d["Up"] = (tr == 1)
    d["Down"] = (tr == 2)
    d["Left"] = (tr == 3)
    d["Right"] = (tr == 4)
    sx = float(fr["stick_x"])
    d["StickX"] = -sx if invert_x else sx
    d["StickY"] = float(fr["stick_y"])
    return d


def quantize_chunk(chunk, in_countdown: bool, invert_x: bool = False) -> int:
    avg_x = sum(c["stick_x"] for c in chunk) / len(chunk)
    if invert_x:
        avg_x = -avg_x
    r_on = sum(1 for c in chunk if c["drift_r"]) >= (len(chunk) + 1) // 2
    # Any wheelie/trick D-pad input (Up/Left/Right) maps to Up in the 40-action space
    up_on = any(int(c.get("trick_raw", 0)) in (1, 3, 4) for c in chunk)
    if in_countdown:
        l_on = sum(1 for c in chunk if c["a"]) >= (len(chunk) + 1) // 2
    else:
        l_on = any(c["item_l"] for c in chunk)
    return encode_action_40(avg_x, r_on, up_on, l_on)


async def load_and_wait_stage1():
    global current_buttons
    current_buttons = BASE_GC.copy()
    savestate.load_from_file(str(SAVESTATE_PATH))
    for _ in range(2):
        await event.frameadvance()
    addr_stage = resolve_addr(0x809BD730, [0x28])
    addr_com = resolve_addr(0x809BD730, [0xC, 0x0, 0xC])
    addr_speed = resolve_addr(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x20])
    wait = 0
    while memory.read_u32(addr_stage) == 0 and wait < 600:
        current_buttons = BASE_GC.copy()
        await event.frameadvance()
        wait += 1
    return addr_stage, addr_com, addr_speed, wait


LOG_PATH.write_text("", encoding="utf-8")
log("Starting auto-calibrated 60 FPS RKG replay recorder...")

if not SAVESTATE_PATH.exists():
    log(f"[ERROR] Missing savestate: {SAVESTATE_PATH}")
    raise FileNotFoundError(str(SAVESTATE_PATH))

rkg_files = sorted(glob.glob(str(GHOSTS_DIR / "*.rkg")))
log(f"Found {len(rkg_files)} .rkg files in {GHOSTS_DIR}")

for _ in range(4):
    await event.frameadvance()

event.on_frameadvance(_apply_cb)

# ---- STEP 1: Measure exact stage==1 duration and calibrate exact start delay on Ghost #1 ----
probe_parsed = parse_rkg(rkg_files[0])
probe_frames = probe_parsed["frames"]

addr_stage, addr_com, addr_speed, intro_w = await load_and_wait_stage1()
stage1_len = 0
while memory.read_u32(addr_stage) == 1 and stage1_len < 600:
    current_buttons = BASE_GC.copy()
    await event.frameadvance()
    stage1_len += 1
log(f"Measured savestate timing: intro_wait={intro_w}f, stage1_len={stage1_len}f")

# Test exact single-frame countdown delays around stage1_len - 236 (= 4f).
# StickX polarity invert_x=False was already verified (1.423 vs 1.154).
base_dly = max(0, stage1_len - 236)
candidates = []
for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4):
    dly = base_dly + delta
    if dly >= 0 and dly not in candidates:
        candidates.append(dly)

best_cfg = (base_dly, False, 0.0, 0.0)
log("Calibrating exact 1-frame RKG start delay on Ghost #1 (up to 1700 frames = full Lap 1)...")
for dly in candidates:
    inv_x = False
    addr_stage, addr_com, addr_speed, _ = await load_and_wait_stage1()
    for _ in range(dly):
        current_buttons = BASE_GC.copy()
        await event.frameadvance()

    max_c = 0.0
    st2_f = None
    spd_at_go_plus_30 = 0.0
    stall = 0
    test_len = min(1700, len(probe_frames))
    for fi in range(test_len):
        current_buttons = rkg_frame_to_gc(probe_frames[fi], invert_x=inv_x)
        await event.frameadvance()
        st = memory.read_u32(addr_stage)
        c = memory.read_f32(addr_com)
        if st == 2 and st2_f is None:
            st2_f = fi
        if st2_f is not None and fi == st2_f + 30:
            spd_at_go_plus_30 = memory.read_f32(addr_speed)
        if c > max_c + 1e-5:
            max_c = c
            stall = 0
        elif st == 2:
            stall += 1
        if max_c >= 2.05 or stall > 180:
            break
    log(f"  probe delay={dly:3d}f -> stage2@f={st2_f} spd+30={spd_at_go_plus_30:5.1f} max_com={max_c:.3f}")
    if max_c > best_cfg[2]:
        best_cfg = (dly, inv_x, max_c, spd_at_go_plus_30)
    # Early exit as soon as Ghost #1 cleanly finishes Lap 1!
    if max_c >= 2.00 and spd_at_go_plus_30 >= 80.0:
        break

best_delay, best_invert_x, best_probe_com, _ = best_cfg
log(f"Selected calibration: delay={best_delay}f, invert_x={best_invert_x} (probe max_com={best_probe_com:.3f})\n")

# ---- STEP 2: Full 60 FPS replay & recording of all 10 ghosts ----
all_states = []
all_actions = []
kept = 0

for idx, rkg_path in enumerate(rkg_files):
    name = os.path.basename(rkg_path)
    parsed = parse_rkg(rkg_path)
    if parsed["track_id"] != 0x08:
        log(f"[SKIP] {name}: track_id=0x{parsed['track_id']:02X}")
        continue

    rkg_frames = parsed["frames"]
    addr_stage, addr_com, addr_speed, _ = await load_and_wait_stage1()

    for _ in range(best_delay):
        current_buttons = BASE_GC.copy()
        await event.frameadvance()

    # Capture initial frame stack without consuming an extra logic frame before loop
    (w, h, data) = await event.framedrawn()
    f0 = process_frame(w, h, data)
    stack = np.repeat(f0[None, :, :], FRAMESTACK, axis=0)

    ep_states = []
    ep_actions = []
    max_com = 0.0
    max_speed = 0.0
    stage2_frame = None
    stall_frames = 0

    n_f = len(rkg_frames)
    f_idx = 0
    while f_idx < n_f:
        chunk_end = min(n_f, f_idx + FRAMESKIP)
        chunk = rkg_frames[f_idx:chunk_end]
        cur_stage = memory.read_u32(addr_stage)
        in_cd = (cur_stage < 2)

        q_act = quantize_chunk(chunk, in_countdown=in_cd, invert_x=best_invert_x)
        ep_states.append(stack.copy())
        ep_actions.append(q_act)

        # Advance EVERY single RKG frame with event.frameadvance() so playback stays 1:1 synced!
        for k, fr in enumerate(chunk):
            current_buttons = rkg_frame_to_gc(fr, invert_x=best_invert_x)
            await event.frameadvance()

            st = memory.read_u32(addr_stage)
            com = memory.read_f32(addr_com)
            spd = memory.read_f32(addr_speed)
            if st == 2 and stage2_frame is None:
                stage2_frame = f_idx + k
            if com > max_com + 1e-5:
                max_com = com
                stall_frames = 0
            elif st == 2:
                stall_frames += 1
            if spd > max_speed:
                max_speed = spd

        # Capture the rendered image of the final frame of the chunk (advances 0 logic frames)
        (w, h, data) = await event.framedrawn()
        new_f = process_frame(w, h, data)
        stack[:-1] = stack[1:]
        stack[-1] = new_f

        f_idx = chunk_end
        if max_com >= 4.0 or stall_frames > 270:
            break

    # Trim any trailing stalled steps if ghost desynced late
    valid_steps = len(ep_actions)
    if stall_frames > 0 and max_com < 4.0:
        valid_steps = max(0, len(ep_actions) - (stall_frames // FRAMESKIP) - 10)

    log(f"[{idx+1:2d}/{len(rkg_files)}] {name:28s} | stage2@f={stage2_frame} | "
        f"max_com={max_com:.3f} | max_spd={max_speed:.1f} | kept_steps={valid_steps}/{len(ep_actions)}")

    if max_com >= 2.0 and valid_steps >= 150:
        all_states.extend(ep_states[:valid_steps])
        all_actions.extend(ep_actions[:valid_steps])
        kept += 1

if all_states:
    states_arr = np.asarray(all_states, dtype=np.uint8)
    actions_arr = np.asarray(all_actions, dtype=np.int64)
    np.savez_compressed(str(OUT_NPZ), states=states_arr, actions=actions_arr)
    mb = OUT_NPZ.stat().st_size / (1024 ** 2)
    log(f"\n[DONE] Saved {OUT_NPZ} | ghosts={kept}/{len(rkg_files)} | "
        f"samples={len(actions_arr):,} | size={mb:.1f} MB")
else:
    log("\n[WARN] No ghosts reached >= 2.0 RaceCompletion. Check calibration lines above.")
log("FINISHED! You can close Dolphin now.")
