# slave.py

print("Script Started!")

from dolphin import event, gui, savestate, memory, controller

import sys
import os
import inspect
from pathlib import Path

script_directory = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
script_directory = Path(script_directory)

shared_site_path = script_directory / "shared_site.txt"

# add libraries from your python install (needs to match dolphin version (currently 3.12))
if shared_site_path.exists() and shared_site_path.is_file():
    with open(shared_site_path, 'r', encoding='utf-8') as file:
        site_path = file.read()
    
    sys.path.append(site_path)

# Now we can import other libraries safely
try:
    import time
    import json
    import traceback
    import random
    import math
    import numpy as np
    from collections import deque
    from multiprocessing.connection import Client
    from PIL import Image, ImageEnhance
    from multiprocessing import shared_memory
    from copy import deepcopy
except Exception as e:
    print(e)
    raise Exception("stop")

def increment_alive(path='alive.txt'):
    path = script_directory / Path(path)
    alive_num = int(path.read_text().strip()) if path.exists() else 0
    path.write_text(str(alive_num + 1))
    return alive_num

save_states_path = script_directory / "MarioKartSaveStates"

instance_info_folder = script_directory / Path('instance_info')

# Read pid from pid_num.txt
pid = int((instance_info_folder / 'pid_num.txt').read_text().strip())

# Read our specific ID
id = int((instance_info_folder / f'instance_id{pid}.txt').read_text().strip())

# Write our own PID into script_pid{id}.txt
(instance_info_folder / f'script_pid{id}.txt').write_text(str(os.getpid()))

alive_num = increment_alive()

num_envs = int((instance_info_folder / 'num_envs.txt').read_text().strip())

log_path = instance_info_folder / f'slave_{id}.log'
def log_exc(exc: BaseException):
    with open(log_path, 'a') as f:
        f.write('— Exception occurred —\n')
        traceback.print_exc(file=f)
        f.write('\n\n')


FILE_PATH = script_directory / "shared_value.txt"

if not FILE_PATH.exists():
    FILE_PATH = script_directory.parent / "shared_value.txt"

print(f"FILE_PATH: {FILE_PATH}")

def get_value() -> float:
    """
    Read a float from shared_value.txt in the current directory.
    If it doesn’t exist yet, create it with INITIAL_VALUE.
    """
    if not FILE_PATH.exists():
        raise Exception("File doesn't exist!")
    return float(FILE_PATH.read_text().strip())

def set_value(new_val: float):
    """
    Overwrite shared_value.txt in the current directory with the given float.
    """
    FILE_PATH.write_text(str(float(new_val)))

class Memory:
    class Addresses:
        def __init__(self):
            # RaceManagerPlayer
            self.RaceCompletion = self.resolve_address(0x809BD730, [0xC, 0x0, 0xC])
            # LapCompletion was on a per-checkpoint basis, RaceCompletion is interpolated

            self.currentLap = self.resolve_address(0x809BD730, [0xC, 0x0, 0x24])
            self.maxLap = self.resolve_address(0x809BD730, [0xC, 0x0, 0x26])
            self.raceFlags = self.resolve_address(0x809BD730, [0xC, 0x0, 0x38])
            self.countdownTimer = self.resolve_address(0x809BD730, [0x22])
            self.stage = self.resolve_address(0x809BD730, [0x28])

            # KartDynamics - Iterate 3 times with 4 bytes offset to get X, Y and Z.
            self.position = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x18])
            self.acceleration_KartDynamics = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x4, 0x80])
            self.mainRotation = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x4, 0xF0])
            self.internalVelocity = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x4, 0x14C])
            self.externalVelocity = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x4, 0x74])
            self.angularVelocity = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x4, 0xA4])
            self.velocity = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x4, 0xD4])

            # KartMove
            self.speed = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x20])
            self.acceleration_KartMove = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x30])
            self.miniturboCharge = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x44, 0xFE])

            # Can be used as a mushroom timer as well
            self.offroadInvincibility = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x148])

            self.wheelieFrames = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x2A8])
            self.wheelieCooldown = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x2B6])
            self.leanRot = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x294])

            # KartState
            self.bitfield0 = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x4, 0x4])
            self.bitfield2 = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x4, 0xC])

            # KartCollide
            self.surfaceFlags = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x18, 0x18, 0x2C])

            # Misc
            self.mushroomCount = self.resolve_address(0x809C3618, [0x14, 0x90])
            self.hopPos = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x44, 0x22C])

            # I added
            self.mt_boost_timer = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x102])
            self.airtime = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x4, 0x1C])
            self.allmt = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x10C])
            self.mush_and_boost = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x110])
            self.floor_collision_count = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x18, 0x40])
            self.race_position = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x18, 0x3C])
            self.respawn_timer = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x18, 0x18, 0x48])

            # this is called m_types in KartPhysics->CollisionGroup->CollisionData
            self.wall_collide = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x8, 0x90, 0x8, 0x8])

            self.soft_speed_limit = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x18])

            self.trickableTimer = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x4, 0xA6])

            self.trick_cooldown = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x258, 0x38])

        @staticmethod
        def resolve_address(base_address, offsets):
            """
            This is a helper function to allow multiple ptr dereferences in
            quick succession. base_address is dereferenced first, and then
            offsets are applied.
            """
            current_address = memory.read_u32(base_address)
            for offset in offsets:
                value_address = current_address + offset
                current_address = memory.read_u32(current_address + offset)

            return value_address

    def __init__(self):
        self.addresses = self.Addresses()

        # RaceManagerPlayer
        self.RaceCompletion: float = 0.0
        self.currentLap: int = 0
        self.countdownTimer: int = 0
        self.stage: int = 0

        # KartDynamics = list[float]
        self.position = np.array([0.0, 0.0, 0.0])
        self.acceleration_KartDynamics = np.array([0.0, 0.0, 0.0])
        self.mainRotation = np.array([0.0, 0.0, 0.0, 0.0])
        self.mainRotationEuler = np.array([0.0, 0.0, 0.0])
        self.internalVelocity = np.array([0.0, 0.0, 0.0])
        self.externalVelocity = np.array([0.0, 0.0, 0.0])
        self.angularVelocity = np.array([0.0, 0.0, 0.0])
        self.velocity = np.array([0.0, 0.0, 0.0])

        # KartMove
        self.speed: float = 0.0
        self.acceleration_KartMove: float = 0.0
        self.miniturboCharge: int = 0
        self.offroadInvincibility = False
        self.wheelieFrames: int = 0
        self.wheelieCooldown: int = 0
        self.leanRot: float = 0.0

        # KartState
        self.bitfield2: int = 0
        self.isWheelie = False

        # KartCollide
        self.surfaceFlags: int = 0
        self.isAboveOffroad = False
        self.isTouchingOffroad = False

        # Misc
        self.mushroomCount = 0
        self.hopPos = 0

        # Oil Spill Radians and Distance
        self.oilSpillRadians = 0.0
        self.oilSpillDistance = 0.0

        # Boost Panel Radians and Distance
        self.boostPanelRadians = 0.0
        self.boostPanelDistance = 0.0

        # I added
        self.mt_boost_timer = 0
        self.airtime = 0
        self.allmt = 0
        self.mush_and_boost = 0
        self.floor_collision_count = 2
        self.race_position = 12
        self.respawn_timer = 0
        self.wall_collide = 0
        self.speed_limit = 100

        self.trickableTimer = 0
        self.trick_cooldown = 0
        self.maxLap = 0
        self.raceFlags = 0
        self.bitfield0 = 0

    def update(self):
        # Fast hot-path: read only the 10 addresses needed for phased rewards & telemetry.
        self.race_position = memory.read_u8(self.addresses.race_position)
        self.RaceCompletion = memory.read_f32(self.addresses.RaceCompletion)
        self.maxLap = memory.read_u8(self.addresses.maxLap)
        self.raceFlags = memory.read_u32(self.addresses.raceFlags)
        self.stage = memory.read_u32(self.addresses.stage)
        self.bitfield0 = memory.read_u32(self.addresses.bitfield0)
        self.speed = memory.read_f32(self.addresses.speed)
        self.surfaceFlags = memory.read_u32(self.addresses.surfaceFlags)
        self.isTouchingOffroad = (self.surfaceFlags & 0x40) != 0
        self.offroadInvincibility = memory.read_u16(self.addresses.offroadInvincibility)
        self.mt_boost_timer = memory.read_u16(self.addresses.mt_boost_timer)

    def update_full(self):
        # Full memory read (kept available for future reward phases in ESTRATEGIA.md)
        self.mt_boost_timer = memory.read_u16(self.addresses.mt_boost_timer)
        self.airtime = memory.read_u16(self.addresses.airtime)

        self.allmt = memory.read_u16(self.addresses.allmt)
        self.mush_and_boost = memory.read_u16(self.addresses.mush_and_boost)
        self.floor_collision_count = memory.read_u16(self.addresses.floor_collision_count)

        self.race_position = memory.read_u8(self.addresses.race_position)
        self.respawn_timer = memory.read_u16(self.addresses.respawn_timer)
        self.wall_collide = memory.read_u32(self.addresses.wall_collide)

        self.speed_limit = memory.read_f32(self.addresses.soft_speed_limit)

        # RaceManagerPlayer
        self.RaceCompletion = memory.read_f32(self.addresses.RaceCompletion)

        self.currentLap = memory.read_u16(self.addresses.currentLap)
        self.countdownTimer = memory.read_u16(self.addresses.countdownTimer)
        self.stage = memory.read_u32(self.addresses.stage)

        # KartMove
        self.speed = memory.read_f32(self.addresses.speed)

        self.offroadInvincibility = memory.read_u16(self.addresses.offroadInvincibility)

        # KartCollide
        self.surfaceFlags = memory.read_u32(self.addresses.surfaceFlags)
        self.isTouchingOffroad = self.surfaceFlags & (1 << (7 - 1)) != 0

        # Misc
        self.mushroomCount = memory.read_u32(self.addresses.mushroomCount)
        self.hopPos = memory.read_f32(self.addresses.hopPos)

        self.trickableTimer = memory.read_u16(self.addresses.trickableTimer)
        self.trick_cooldown = memory.read_u16(self.addresses.trick_cooldown)

    @staticmethod
    def Quat2Euler(quaternion):

        x, y, w, z = quaternion

        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)

        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return np.array([np.degrees(roll), np.degrees(pitch), np.degrees(yaw)])

class DolphinInstance:
    def __init__(self, id):

        address = ('localhost', 26330 + id)
        print(f"Connecting to master at {address}...")
        self.conn = Client(address, authkey=b'secret password')
        print("Connected to master!")

        self.window_x = 140
        self.window_y = 75

        self.bestL1 = 999999
        self.bestL2 = 999999
        self.best_time = get_value()
        self.save_idx = 10

        self.reset_frame_buffer = False

        self.env_id = id

        self.framestack = 4
        self.frameskip = 4
        self.frames = deque([], maxlen=self.framestack) #frame buffer for framestacking
        self.num_envs = num_envs
        print(f"Num envs{self.num_envs}")

        try:
            # setup shared memory
            if(sys.version_info[1] < 13):
                self.shm = shared_memory.SharedMemory(name="states_shm")
            else:
                # Make sure that the shared memory doesn't get deleted on upon exiting script by setting track=False
                self.shm = shared_memory.SharedMemory(name="states_shm", track=False)
            self.states = np.ndarray(
                (self.num_envs, self.framestack, self.window_y, self.window_x),
                dtype=np.uint8,
                buffer=self.shm.buf
            )
        except Exception as e:
            print(e)
            print("Error when creating shared memory")

        self.define_action_space()
        # Cache savestate paths once at startup instead of scanning disk on every reset
        self.save_states = [
            str(file) for file in Path(save_states_path).rglob('*')
            if file.is_file() and ".s" in file.name
        ]
        if not self.save_states:
            raise FileNotFoundError(f"No savestates found in {save_states_path}")
        self._resample_filter = getattr(Image, "Resampling", Image).BILINEAR
        self.reset()

    def define_action_space(self):

        base_dic = {
            "Left": False, "Right": False, "Down": False,
            "Up": False, "Z": False, "R": False, "L": False,
            "A": True, "B": False, "X": False, "Y": False,
            "Start": False, "StickX": 0, "StickY": 0, "CStickX": 0,
            "CStickY": 0, "TriggerLeft": 0, "TriggerRight": 0,
            "AnalogA": 0, "AnalogB": 0, "Connected": True
        }
        self.wii_dic = base_dic.copy()

        # Define discrete action values
        self.stickX_values = [-1, -0.4, 0, 0.4, 1]
        self.r_values = [False, True]
        self.up_values = [False, True]
        self.l_values = [False, True]
        # Compute total number of discrete actions
        self.n_actions = (len(self.stickX_values) *
                          len(self.r_values) *
                          len(self.up_values) *
                          len(self.l_values))

        # Precompute controller dicts for all discrete actions (O(1) lookup per frame):
        # - _action_dicts (stage >= 2): A always held during race
        # - _countdown_action_dicts (stage == 1): agent controls A via the L bit to learn start boost / avoid burnout
        # - _intro_dict (stage == 0): neutral during intro camera pan
        self._intro_dict = base_dic.copy()
        self._intro_dict["A"] = False
        self._action_dicts = []
        self._countdown_action_dicts = []
        for action in range(self.n_actions):
            stick_idx = action // (2 * 2 * 2)
            rem = action % (2 * 2 * 2)
            r_idx = rem // (2 * 2)
            rem = rem % (2 * 2)
            up_idx = rem // 2
            l_idx = rem % 2
            d = base_dic.copy()
            d["StickX"] = self.stickX_values[stick_idx]
            d["R"] = self.r_values[r_idx]
            d["Up"] = self.up_values[up_idx]
            d["L"] = self.l_values[l_idx]
            self._action_dicts.append(d)

            dc = d.copy()
            dc["A"] = self.l_values[l_idx]
            dc["L"] = False
            self._countdown_action_dicts.append(dc)

    def send_init_state(self, img):
        self.states[self.env_id] = img
        self.conn.send("Sent initial states")

    def recieve_action(self):
        self.applied_action = self.conn.recv()

    def send_transition(self, reward, terminal, trun, new_img, ep_info=None):
        # write into shared memory

        if self.reset_frame_buffer:
            # Overwrite the entire frame stack with the new frame
            self.states[self.env_id, ...] = new_img
            self.reset_frame_buffer = False
        else:
            # Shift frames left: frames 1..end → 0..end-1
            self.states[self.env_id, :-1] = self.states[self.env_id, 1:]
            # Add new frame at the end (index -1)
            self.states[self.env_id, -1] = new_img

        # send the rest over the socket
        self.conn.send((reward, terminal, trun, ep_info if ep_info is not None else {}))


    def process_indiv_frame(self, img):
        # Convert RGB -> greyscale and downsample with fast BILINEAR (2.5-3x faster than default BICUBIC)
        image = img.convert("L").resize((self.window_x, self.window_y), self._resample_filter)
        # PIL "L" mode is already uint8; avoid redundant .astype() copy
        return np.asarray(image)

    def process_frame(self, img):
        """
        :param img: numpy array of most recent (frame_pool) frames
        :return: returns the pooled observation
        """
        if len(img) == 1:
            return img[0]
        return np.maximum(img[0], img[1])

    def get_mem_values(self):
        self.memory_tracker.update()

        self.mem_speed = self.memory_tracker.speed
        self.mem_race_pos = self.memory_tracker.race_position
        self.mem_race_com = self.memory_tracker.RaceCompletion
        self.mem_max_lap = self.memory_tracker.maxLap
        self.mem_race_flags = self.memory_tracker.raceFlags
        self.mem_bitfield0 = self.memory_tracker.bitfield0
        self.mem_offroad_invin = self.memory_tracker.offroadInvincibility
        self.mem_touching_offroad = self.memory_tracker.isTouchingOffroad
        self.mem_mt_boost = self.memory_tracker.mt_boost_timer
        self.mem_race_stage = self.memory_tracker.stage

    def _load_phase_config(self):
        cfg_path = instance_info_folder / "phase_config.json"
        phase = 0
        random_start_frames = 0
        forced_savestate = None
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
                phase = int(cfg.get("phase", 0))
                random_start_frames = int(cfg.get("random_start_frames", 0))
                forced_savestate = cfg.get("savestate") or None
            except Exception:
                pass
        self.phase = phase
        self.random_start_frames = max(0, random_start_frames)
        self.forced_savestate = forced_savestate

    def sync_after_reset(self):
        """Re-baseline episode trackers after savestate load (and optional random start frames)."""
        self.get_mem_values()
        self.ep_length = 0
        self.frames_since_chkpt = 0
        self.wrong_way_frames = 0
        self.start_race_com = self.mem_race_com
        self.max_race_com = self.mem_race_com
        self.prev_race_com = self.mem_race_com
        self.prev_max_lap = self.mem_max_lap
        self.prev_wall_touch = (self.mem_bitfield0 & 0x60) != 0
        self.prev_r_pressed = False
        self.prev_mt_boost = self.mem_mt_boost
        self.ep_wall_hits = 0
        self.ep_end_reason = ""
        # Position hysteresis state for Phase 3 overtaking
        self.stable_pos = self.mem_race_pos
        self.candidate_pos = self.mem_race_pos
        self.candidate_pos_frames = 0
        # Sync legacy checkpoint index for phase 0
        self.current_checkpoint = 0
        while self.mem_race_com > self.checkpoints[self.current_checkpoint]:
            self.current_checkpoint += 1

    def reset(self):
        # Reload phase config on every episode so automatic phase promotions take effect live
        self._load_phase_config()

        # this action will be applied directly before the frame is drawn
        self.applied_action = 0

        self.num_checkpoints_per_lap = 10  # 3 laps total
        self.checkpoints = []
        self.current_checkpoint = 0

        num_checkpoints_per_lap = 10
        num_laps = 3
        start = 1.0
        end = 4.0
        lap_length = (end - start) / num_laps  # 1.0

        for lap in range(num_laps):
            lap_start = start + lap * lap_length
            step = lap_length / num_checkpoints_per_lap
            for i in range(1, num_checkpoints_per_lap + 1):
                self.checkpoints.append(round(lap_start + i * step, 10))
        self.checkpoints.append(9999.)

        # pick savestate: forced exact savestate (for eval / RKG recording) or random (for training)
        chosen = None
        if getattr(self, "forced_savestate", None):
            if os.path.isfile(self.forced_savestate):
                chosen = self.forced_savestate
            else:
                for s in self.save_states:
                    if os.path.basename(s) == self.forced_savestate or s == self.forced_savestate:
                        chosen = s
                        break
        if chosen is None:
            chosen = random.choice(self.save_states)
        self._last_savestate = os.path.basename(chosen)
        savestate.load_from_file(chosen)

        self.memory_tracker = Memory()
        self.sync_after_reset()

    def build_ep_info(self):
        laps_gained = max(0.0, float(self.max_race_com) - float(self.start_race_com))
        return {
            "finished": self.ep_end_reason == "finish",
            "timeout": self.ep_end_reason == "timeout",
            "end_reason": self.ep_end_reason,
            "won": (self.ep_end_reason == "finish") and (int(self.mem_race_pos) == 1),
            "race_pos": int(self.mem_race_pos),
            "max_race_com": float(self.max_race_com),
            "laps_gained": laps_gained,
            "wall_hits": int(self.ep_wall_hits),
            "ep_frames": int(self.ep_length),
            "savestate": getattr(self, "_last_savestate", ""),
            "phase": int(self.phase),
        }

    def apply_action(self, action):
        self.applied_action = action
        stage = getattr(self, "mem_race_stage", 2)
        if stage >= 2:
            controller.set_gc_buttons(0, self._action_dicts[action])
        elif stage == 1:
            controller.set_gc_buttons(0, self._countdown_action_dicts[action])
        else:
            controller.set_gc_buttons(0, self._intro_dict)

    def get_reward_terminal_trun(self):
        reward = 0.0
        terminal = False
        trun = False

        # refresh memory values
        self.get_mem_values()
        self.ep_length += 1

        # Wall collision rising-edge detection (bitfield0: 0x40 wall | 0x20 wall type 3)
        wall_touch = (self.mem_bitfield0 & 0x60) != 0
        wall_hit_edge = wall_touch and (not self.prev_wall_touch) and (self.mem_race_stage == 2)
        self.prev_wall_touch = wall_touch
        if wall_hit_edge:
            self.ep_wall_hits += 1

        # ---- Phase 0: Original baseline reward (10 discrete checkpoints per lap) ----
        if self.phase == 0:
            if self.mem_race_com > self.max_race_com and (self.mem_race_com - self.max_race_com) < 0.25:
                self.max_race_com = self.mem_race_com

            if self.mem_race_com > self.checkpoints[self.current_checkpoint]:
                reward += 1.0
                self.current_checkpoint += 1
                self.frames_since_chkpt = 0

            if self.mem_race_com >= 4.0:
                reward = (13 - self.mem_race_pos) / 2.0
                terminal = True
                self.ep_end_reason = "finish"
            elif self.mem_race_stage == 4:
                reward = -1.0
                terminal = True
                self.ep_end_reason = "race_ended"
            elif self.frames_since_chkpt > 700:
                reward = -1.0
                terminal = True
                self.ep_end_reason = "timeout"

            self.frames_since_chkpt += 1
            return reward, terminal, trun

        # ---- Phases 1, 2, 3 (ESTRATEGIA.md + REVISION_ESTRATEGIA.md) ----
        # Only track progress/penalties/timeout once the race is actually running (stage == 2),
        # so intro/countdown savestates (like s01) never get penalized or time out at start.
        wrong_way_terminal = False
        if self.mem_race_stage == 2:
            delta = self.mem_race_com - self.max_race_com
            step_delta = self.mem_race_com - self.prev_race_com
            self.prev_race_com = self.mem_race_com

            lakitu_wrong_way = (self.mem_race_flags & 0x4) != 0

            if 1e-5 < delta < 0.25:
                if self.phase >= 3:
                    # Speed-weighted progress (unexploitable: only pays when beating max_race_com).
                    # Rewards wheelies, boost pads, tight lines and avoiding grass every frame,
                    # while keeping ~1.0x Q-value scale at safe 55 km/h speed for smooth warm start.
                    speed_factor = 0.7 + 0.5 * min(max(self.mem_speed, 0.0) / 90.0, 1.3)
                    reward += 10.0 * delta * speed_factor
                else:
                    reward += 10.0 * delta
                self.max_race_com = self.mem_race_com
                self.frames_since_chkpt = 0
                self.wrong_way_frames = 0
            elif (-0.02 < step_delta < -1e-5) or lakitu_wrong_way:
                # Actively driving wrong-way OR facing wrong-way (Lakitu U-turn sign on, even
                # while sitting still farming standstill mini-turbos on the grass).
                backward = max(0.0, -step_delta) if -0.02 < step_delta < 0.0 else 0.0
                reward -= (15.0 * backward + 0.01)
                self.frames_since_chkpt += 1
                self.wrong_way_frames += 1
                if self.wrong_way_frames >= 120 or (self.wrong_way_frames >= 15 and (self.max_race_com - self.mem_race_com) > 0.05):
                    wrong_way_terminal = True
            else:
                # Standing still (speed < 10, e.g. farming standstill mini-turbos or stuck on wall)
                # gets a strong per-frame penalty; merely not beating max while moving gets -0.002/frame.
                if abs(self.mem_speed) < 10.0:
                    reward -= 0.01
                else:
                    reward -= 0.002
                self.frames_since_chkpt += 1
                if step_delta > 1e-5:
                    self.wrong_way_frames = 0

            # Wall collision flank penalty
            if wall_hit_edge:
                reward -= 0.2

            # Phase >= 3 driving technique shaping:
            # 1) Smart offroad penalty: punish grass ONLY when NOT boosted by mushroom/star/boost pad
            # 2) Anti-hop-spam: tiny -0.04 on R rising edge (holding R to drift is free!)
            # 3) Real racing mini-turbo bonus: +0.50 on mt_boost_timer edge while racing on road
            if self.phase >= 3:
                if self.mem_touching_offroad and self.mem_offroad_invin == 0:
                    reward -= 0.008

                r_pressed = self._action_dicts[self.applied_action]["R"]
                if r_pressed and not self.prev_r_pressed:
                    reward -= 0.04
                self.prev_r_pressed = r_pressed

                mt_started = (self.mem_mt_boost > 0) and (self.prev_mt_boost == 0)
                self.prev_mt_boost = self.mem_mt_boost
                if mt_started and self.mem_speed >= 45.0 and (not self.mem_touching_offroad) and delta > 0.0:
                    reward += 0.50

            # Phase >= 2: Lap completion bonus (+2 via maxLap, never farmable in reverse;
            # requires maxLap >= 2 so crossing start line 0->1 on s01 does not pay)
            if self.phase >= 2 and self.mem_max_lap > self.prev_max_lap:
                if self.mem_max_lap >= 2:
                    completed_laps = self.mem_max_lap - max(1, self.prev_max_lap)
                    if completed_laps > 0:
                        reward += 2.0 * completed_laps
                self.prev_max_lap = self.mem_max_lap

            # Note: 30-frame delayed overtaking (+0.3/-0.5) was disabled because off-screen CPU battles
            # and the 30-frame lag (7.5 steps > n_step=3) injected unpredictable TD-error noise into PER,
            # causing loss creep (0.06 -> 0.25) on layer_norm=0 models. Speed-weighted progress, smart
            # offroad, anti-hop-spam, real mini-turbos (+0.50), lap (+2) and finish (+4 for 1st) remain active.
        elif self.mem_race_stage < 2:
            # Keep baseline synced during intro/countdown
            self.max_race_com = max(self.max_race_com, self.mem_race_com)
            self.prev_race_com = self.mem_race_com
            self.prev_max_lap = max(self.prev_max_lap, self.mem_max_lap)
            self.stable_pos = self.mem_race_pos
            self.candidate_pos = self.mem_race_pos
            self.candidate_pos_frames = 0

        # Terminal checks
        if self.mem_race_com >= 4.0:
            if self.phase >= 2:
                # Added (+=), not overwritten
                reward += (13 - self.mem_race_pos) / 2.0
            if self.phase >= 3 and self.mem_race_pos == 1:
                reward += 4.0
            terminal = True
            self.ep_end_reason = "finish"
        elif self.mem_race_stage == 4:
            reward -= 1.0
            terminal = True
            self.ep_end_reason = "race_ended"
        elif wrong_way_terminal:
            # Heavy sanction + immediate reset for sustained wrong-way driving / Lakitu U-turn
            reward -= 2.5
            terminal = True
            self.ep_end_reason = "timeout"
        elif self.frames_since_chkpt > 300:
            # 5s without beating max RaceCompletion (prevents sitting still farming mini-turbos)
            reward -= 1.0
            terminal = True
            self.ep_end_reason = "timeout"

        return reward, terminal, trun

for i in range(4):
    await event.frameadvance()

env = DolphinInstance(id)

for i in range(8):
    await event.frameadvance()

(width, height, data) = await event.framedrawn()
img = Image.frombytes('RGB', (width, height), data, 'raw')

print("Processing init state...")
last_frame = env.process_indiv_frame(img)
init_stack = np.repeat(last_frame[None, :, :], env.framestack, axis=0)

env.send_init_state(init_stack)

print("Sent init state")

def my_callback():
    env.apply_action(env.applied_action)

event.on_frameadvance(my_callback)
# make sure we apply the action every single frame. Otherwise this can lead to some weird stuttering
# behaviour

reward = 0
terminal = False
trun = False

# Single-frame capture on the final frame of frameskip (Mario Kart Wii has no Atari sprite flicker;
# cuts Vulkan GPU->CPU framebuffer readbacks and PIL resizes in half).
frames_pooled = 1
print("Starting Main Loop...")
while True:

    # get action from main Dolphin Script
    env.recieve_action()

    for i in range(env.frameskip):
        if i >= env.frameskip - frames_pooled:
            # Capture framebuffer only on the final frame of frameskip
            (width, height, data) = await event.framedrawn()
            last_frame = env.process_indiv_frame(Image.frombytes('RGB', (width, height), data, 'raw'))
        else:
            # no frame data, just skip frame
            await event.frameadvance()

        rewardN, terminalN, trunN = env.get_reward_terminal_trun()

        if not terminal and not trun:
            terminal = terminal or terminalN
            trun = trun or trunN
            reward += rewardN

        if terminal or trun:
            # send transition + episode telemetry so master can track metrics & auto-promote phases
            env.send_transition(reward, terminal, trun, last_frame, ep_info=env.build_ep_info())

            # add some time here or dolphin seems to freeze up sometimes
            for _ in range(2):
                await event.frameadvance()

            env.reset()

            # Optional random start frames (breaks Dolphin determinism on the 8 savestates)
            if env.random_start_frames > 0 and env.mem_race_stage == 2:
                n_rand = random.randint(0, env.random_start_frames)
                for r_i in range(max(1, n_rand)):
                    if n_rand > 0 and r_i % 4 == 0:
                        env.applied_action = random.randrange(env.n_actions)
                    await event.frameadvance()
                env.applied_action = 0
                env.sync_after_reset()
            else:
                for _ in range(1):
                    await event.frameadvance()

            # reset frame_buffer
            env.reset_frame_buffer = True
            break

    if not (terminal or trun):
        step_info = {"stage": int(env.mem_race_stage), "race_com": float(env.mem_race_com)} if getattr(env, "forced_savestate", None) else None
        env.send_transition(reward, terminal, trun, last_frame, ep_info=step_info)

    reward = 0
    terminal = False
    trun = False
