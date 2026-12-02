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

# connection settings and savestate order written by DolphinEnv (defaults = the original training setup)
# FASE: 0 = original reward of the repo, 1-4 = curriculum phases of ESTRATEGIA.md
PORT_BASE, SHM_NAME, SAVESTATE_ORDER, FASE = 26330, "states_shm", "random", 0
ipc_path = instance_info_folder / 'ipc.txt'
if ipc_path.exists():
    ipc_lines = ipc_path.read_text().split()
    PORT_BASE = int(ipc_lines[0])
    SHM_NAME = ipc_lines[1]
    if len(ipc_lines) > 2:
        SAVESTATE_ORDER = ipc_lines[2]
    if len(ipc_lines) > 3:
        FASE = int(ipc_lines[3])

# ---- phase 1 reward constants (ESTRATEGIA.md, fase 1) ----
F1_PROGRESS_K = 10.          # reward per unit of RaceCompletion beyond the best so far (0.1 lap = +1)
F1_NO_ADVANCE = -0.001       # per frame racing without RaceCompletion going up
F1_TIMEOUT_FRAMES = 700      # frames racing without beating the best RaceCompletion -> -1 and end
F1_TIMEOUT_MIN_GAIN = 0.002  # only a gain this big resets the timeout (pushing a wall creeps forward a little)
F1_WALL = -0.1               # per wall hit (edge of touching a wall)
F1_FALL = -0.5               # per fall off the track (edge)
F1_OFFROAD_PER_FRAME_LOST = -0.01  # per frame lost in an offroad excursion that was no shortcut
F1_OFFROAD_CAP = -2.         # max penalty per excursion
F1_V_REF = 1. / 2000.        # starting reference on-track progress (RaceCompletion per frame): 1 lap ~ 2000 frames
F1_V_REF_FRAMES = 6000.      # the reference becomes the agent's own on-track pace, averaged over ~this many frames
WALL_DEBOUNCE = 15           # frames without touching a wall before a new contact counts as a new hit
OFFROAD_DEBOUNCE = 5         # on-road frames in a row needed to end an offroad excursion (ignores flicker)
START_CHECK_FRAMES = 90      # frames after the race starts (GO) at which the start is measured
# measured with the start probe (RaceCompletion gained in the first 90 frames after GO): holding A at any tested
# moment of the countdown burns out (0.0000), pressing A right at GO gives 0.0099, every frame later is worse
F1_BAD_START_MAX = 0.001     # gained less than this: bad start (burnt out or very late)
F1_BOOST_START_MIN = 0.0125  # gained more than this: start boost. Provisional: no real start boost was seen yet
F1_BAD_START = -0.5
F1_BOOST_START = 0.5
# KartState bitfield0 bits (REVISION_ESTRATEGIA.md): 0x40 touching wall, 0x20 wall type 3, 0x10 falling out
BF0_WALL = 0x40 | 0x20
BF0_FALLING = 0x10
BF0_HOP_START = 0x80         # set for one frame when a hop starts (verified with the drift probe)
# KartMove (verified with the drift probe): +0xFC drift state (0 none, 1 drifting, 2 mini-turbo ready),
# +0xFE mini-turbo charge (up to 270 on bikes), +0x102 mini-turbo boost timer (starts at 31 when released ready)
F1_USELESS_HOP = -0.02       # hop that does not turn into a drift within HOP_WINDOW frames
HOP_WINDOW = 30
F1_MINITURBO = 0.1           # each mini-turbo that actually fires
MT_CHARGE_MAX = 270
# KartCollide surfaceFlags bit for offroad, as used by the original isTouchingOffroad
SURFACE_OFFROAD = 1 << 6

# ---- probe mode (only for finding memory addresses; never in training) ----
# instance_info/probe.txt with "drift" or "start": the inputs follow a fixed pattern instead of the agent's,
# and candidate memory values are written every frame to instance_info/probe.csv
PROBE = ""
probe_path = instance_info_folder / 'probe.txt'
if probe_path.exists():
    PROBE = probe_path.read_text().strip()
# frame of stage 2 at which A is pressed in each "start" probe episode (None = A held from the beginning)
PROBE_START_FRAMES = [None, 0, 20, 40, 60, 70, 80, 90, 95, 100, 105, 110, 115, 120, 130, 150]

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
            self.drift_state = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0xFC])
            self.mt_charge = self.resolve_address(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0xFE])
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
        self.bitfield0: int = 0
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
        self.drift_state = 0
        self.mt_charge = 0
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

    def update(self):

        # my ones
        self.mt_boost_timer = memory.read_u16(self.addresses.mt_boost_timer)
        self.drift_state = memory.read_u16(self.addresses.drift_state)
        self.mt_charge = memory.read_u16(self.addresses.mt_charge)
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

        # KartState / KartCollide (surfaceFlags was never read in the original, so isTouchingOffroad was always False)
        self.bitfield0 = memory.read_u32(self.addresses.bitfield0)
        self.surfaceFlags = memory.read_u32(self.addresses.surfaceFlags)
        self.isTouchingOffroad = self.surfaceFlags & SURFACE_OFFROAD != 0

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

        address = ('localhost', PORT_BASE + id)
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
                self.shm = shared_memory.SharedMemory(name=SHM_NAME)
            else:
                # Make sure that the shared memory doesn't get deleted on upon exiting script by setting track=False
                self.shm = shared_memory.SharedMemory(name=SHM_NAME, track=False)
            self.states = np.ndarray(
                (self.num_envs, self.framestack, self.window_y, self.window_x),
                dtype=np.uint8,
                buffer=self.shm.buf
            )
        except Exception as e:
            print(e)
            print("Error when creating shared memory")

        self.episode_counter = 0
        self.savestate_name = ""
        self.end_reason = ""
        self.max_race_com = 0.
        self.start_race_com = 0.

        self.define_action_space()
        self.reset()

    def define_action_space(self):

        self.wii_dic = {
            "Left": False, "Right": False, "Down": False,
            "Up": False, "Z": False, "R": False, "L": False,
            "A": True, "B": False, "X": False, "Y": False,
            "Start": False, "StickX": 0, "StickY": 0, "CStickX": 0,
            "CStickY": 0, "TriggerLeft": 0, "TriggerRight": 0,
            "AnalogA": 0, "AnalogB": 0, "Connected": True
        }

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

    def send_init_state(self, img):
        self.states[self.env_id] = img
        self.conn.send("Sent initial states")

    def recieve_action(self):
        self.applied_action = self.conn.recv()

    def mark_drift(self, img):
        """
        Phases >= 1: the mini-turbo sparks are almost invisible at 140x75 in grey, so the drift is drawn into the
        image: a 3x12 block in the top-left corner, black when not drifting, brighter as the charge grows and white
        when the mini-turbo is ready.
        """
        if FASE < 1:
            return img
        mt = self.memory_tracker
        level = 0
        if mt.drift_state == 2:
            level = 255
        elif mt.drift_state == 1:
            level = 60 + int(150 * min(mt.mt_charge, MT_CHARGE_MAX) / MT_CHARGE_MAX)
        img = np.array(img, copy=True)
        img[0:3, 0:12] = level
        return img

    def send_transition(self, reward, terminal, trun, new_img):
        new_img = self.mark_drift(new_img)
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

        # send the rest over the socket; at the end of an episode, also a summary of it
        info = {}
        if terminal or trun:
            info = {
                "savestate": self.savestate_name,
                "fin": self.end_reason,
                "race_completion_max": round(float(self.max_race_com), 4),
                "race_completion_inicio": round(float(self.start_race_com), 4),
                "posicion": int(self.mem_race_pos),
                "frames": int(self.ep_length),
                "fase": FASE,
                "avance_salida": None if self.start_advance is None else round(float(self.start_advance), 5),
                "terminos": {k: round(v, 4) for k, v in self.terms.items()},
                # agent's own on-track pace used to judge offroad excursions, as frames per lap
                "frames_por_vuelta_ref": round(1. / max(getattr(self, "v_track", F1_V_REF), 1e-5)),
                **self.counts,
            }
        self.conn.send((reward, terminal, trun, info))


    def process_indiv_frame(self, img):
        # img == (834, 456), (this is 832 is the X, this is a widescreen image)

        # greyscale
        image = img.convert("L")

        # resize image to our size
        image = image.resize((self.window_x, self.window_y))

        # convert image to numpy uint8
        image = np.asarray(image).astype(np.uint8) #process Uint
        # (x, y)
        return image

    def process_frame(self, img):
        """
        :param img: numpy array of most recent (frame_pool) frames
        :return: returns the pooled observation
        """

        observation = np.maximum(img[0], img[1])
        return observation

    def get_mem_values(self):
        self.memory_tracker.update()

        self.mem_speed = self.memory_tracker.speed

        self.mem_race_pos = self.memory_tracker.race_position

        # max race completion
        self.mem_race_com = self.memory_tracker.RaceCompletion

        self.mem_offroad_invin = self.memory_tracker.offroadInvincibility
        self.mem_touching_offroad = self.memory_tracker.isTouchingOffroad

        self.mem_race_stage = self.memory_tracker.stage
        self.mem_bf0 = self.memory_tracker.bitfield0

    def reset_phase_state(self):
        """Per-episode state for the curriculum rewards (fase >= 1)."""
        self.best_rc = self.mem_race_com
        self.prev_rc = self.mem_race_com
        self.frames_no_best = 0
        self.timeout_ref = self.mem_race_com
        self.prev_wall = bool(self.mem_bf0 & BF0_WALL)
        self.frames_off_wall = WALL_DEBOUNCE
        self.prev_falling = bool(self.mem_bf0 & BF0_FALLING)
        self.in_offroad = False
        self.offroad_frames = 0
        self.offroad_rc0 = 0.
        self.offroad_rc_end = 0.
        self.onroad_streak = 0
        if not hasattr(self, "v_track"):
            # agent's own on-track pace; kept across episodes (one Dolphin = one moving average)
            self.v_track = F1_V_REF
        self.race_start_rc = None      # RaceCompletion when the race (stage 2) started, if seen
        self.starts_before_race = self.mem_race_stage < 2  # only then can the start be measured
        self.race_frames = 0           # frames since stage 2
        self.start_advance = None      # RaceCompletion gained in the first START_CHECK_FRAMES of the race
        self.terms = {}                # reward per term this episode
        self.counts = {"choques_muro": 0, "caidas": 0, "salidas_hierba": 0, "salidas_hierba_malas": 0, "frames_hierba": 0,
                       "saltos": 0, "saltos_inutiles": 0, "derrapes": 0, "miniturbos": 0}
        self.hop_pending = None        # frames since a hop that has not turned into a drift yet
        self.prev_drifting = self.memory_tracker.drift_state > 0
        self.prev_mt_boost = self.memory_tracker.mt_boost_timer

    def add_term(self, name, value):
        self.terms[name] = self.terms.get(name, 0.) + value
        return value

    def reset(self):

        self.ep_length = 0

        # this action will be applied directly before the frame is drawn
        self.applied_action = 0

        self.frames_since_chkpt = 0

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
            # Exclude the lap_start itself (since your tracker starts at 1.0, not 0.0)
            for i in range(1, num_checkpoints_per_lap + 1):
                self.checkpoints.append(round(lap_start + i * step, 10))  # rounding for floating point issues

        # just make sure we don't list index out of range
        self.checkpoints.append(9999.)

        # pick the state to reset to: random for training, in name order for evaluations
        save_states = [file for file in Path(save_states_path).rglob('*') if file.is_file() and ".s" in file.name]
        if PROBE == "start":
            # start probe: always the savestate before the start, pressing A at a different countdown frame each time
            chosen = sorted(save_states, key=lambda f: f.name)[0]
            self.probe_start_frame = PROBE_START_FRAMES[self.episode_counter % len(PROBE_START_FRAMES)]
        elif SAVESTATE_ORDER == "cycle":
            save_states.sort(key=lambda f: f.name)
            chosen = save_states[self.episode_counter % len(save_states)]
        else:
            chosen = random.choice(save_states)
        if PROBE:
            self.probe_cd_frames = 0
            self.probe_race_frames = 0
            if not hasattr(self, "probe_file"):
                self.probe_file = open(instance_info_folder / "probe.csv", "w", buffering=1)
                self.probe_file.write("ep,frame,stage,cd_frames,race_frames,A,R,stick,rc,speed,rm_20,cdtimer,"
                                      + ",".join(f"ks_{o:02x}" for o in (0x4, 0x8, 0xC, 0x10, 0x14)) + ","
                                      + ",".join(f"km_{o:03x}" for o in range(0xF0, 0x118, 2)) + ",mt_old\n")
            self.probe_file.write(f"# ep {self.episode_counter + 1} savestate {chosen.name} "
                                  f"start_frame {getattr(self, 'probe_start_frame', '')}\n")
        self.episode_counter += 1
        self.savestate_name = chosen.name
        savestate.load_from_file(str(chosen))

        self.memory_tracker = Memory()

        self.get_mem_values()
        self.max_race_com = self.mem_race_com
        self.start_race_com = self.mem_race_com
        self.end_reason = ""
        self.reset_phase_state()

        # move our current checkpoint to where we are based on spawn location
        while self.mem_race_com > self.checkpoints[self.current_checkpoint]:
            self.current_checkpoint += 1


    def apply_action(self, action):
        assert 0 <= action < self.n_actions, f"Action must be in 0..{self.n_actions-1}"

        # reset dictionary to default state (A is always held down)
        self.wii_dic = {
            "Left": False, "Right": False, "Down": False,
            "Up": False, "Z": False, "R": False, "L": False,
            "A": True, "B": False, "X": False, "Y": False,
            "Start": False, "StickX": 0, "StickY": 0, "CStickX": 0,
            "CStickY": 0, "TriggerLeft": 0, "TriggerRight": 0,
            "AnalogA": 0, "AnalogB": 0, "Connected": True
        }

        self.get_mem_values()

        # Decode indices. Can't lie ChatGPT did this, idn wtf is going on here
        stick_idx = action // (2 * 2 * 2)
        rem = action % (2 * 2 * 2)
        r_idx = rem // (2 * 2)
        rem = rem % (2 * 2)
        up_idx = rem // 2
        l_idx = rem % 2

        # Set relevant fields
        self.wii_dic["StickX"] = self.stickX_values[stick_idx]
        self.wii_dic["R"] = self.r_values[r_idx]
        self.wii_dic["Up"] = self.up_values[up_idx]
        self.wii_dic["L"] = self.l_values[l_idx]

        if FASE >= 1:
            if self.mem_race_stage < 2:
                # intro and countdown: the L bit is the accelerator, so the agent can time its start
                self.wii_dic["A"] = self.l_values[l_idx]
                self.wii_dic["L"] = False
            elif FASE < 4:
                # phases 1-3: items are not used in the race (ESTRATEGIA.md, "Objetos en las fases 1-3")
                self.wii_dic["L"] = False

        if PROBE:
            self.probe_inputs()

        self.applied_action = action
        controller.set_gc_buttons(0, self.wii_dic)

        if PROBE:
            self.probe_log()

    # ---------------- probe mode ----------------
    def probe_inputs(self):
        """Fixed input patterns that replace the agent's, to see which memory values react."""
        stage = self.mem_race_stage
        if stage == 1:
            self.probe_cd_frames += 1
        if stage == 2:
            self.probe_race_frames += 1
        d = self.wii_dic
        d["L"] = False
        d["Up"] = False
        d["R"] = False
        d["StickX"] = 0
        if PROBE == "start":
            start = self.probe_start_frame
            d["A"] = True if start is None else (stage == 2 and self.probe_race_frames >= start)
        elif PROBE == "drift":
            d["A"] = True
            if stage == 2:
                f = self.probe_race_frames % 300
                if 60 <= f < 75:       # hop turning right, so the drift goes right
                    d["R"] = True
                    d["StickX"] = 1
                elif 75 <= f < 140:    # keep drifting tight (charges fastest) until the mini-turbo is ready, then release
                    d["R"] = True
                    d["StickX"] = 1
                elif 240 <= f < 246:   # short tap of R going straight: a hop that does not become a drift
                    d["R"] = True

    def probe_log(self):
        ks = self.memory_tracker.addresses.bitfield0 - 0x4   # KartState
        km = self.memory_tracker.addresses.speed - 0x20      # KartMove
        row = [self.episode_counter, self.ep_length, self.mem_race_stage, self.probe_cd_frames,
               self.probe_race_frames, int(self.wii_dic["A"]), int(self.wii_dic["R"]), self.wii_dic["StickX"],
               round(float(self.mem_race_com), 5), round(float(self.mem_speed), 3),
               memory.read_u32(self.memory_tracker.addresses.stage - 0x8),      # RaceManager +0x20: race frames
               self.memory_tracker.countdownTimer]
        row += [memory.read_u32(ks + off) for off in (0x4, 0x8, 0xC, 0x10, 0x14)]
        row += [memory.read_u16(km + off) for off in range(0xF0, 0x118, 2)]
        row += [memory.read_u16(self.memory_tracker.addresses.miniturboCharge)]
        self.probe_file.write(",".join(str(v) for v in row) + "\n")

    def get_reward_terminal_trun(self):
        if FASE >= 1:
            return self.reward_fase1()

        reward = 0.
        terminal = False
        trun = False

        # refresh memory values
        self.get_mem_values()

        self.ep_length += 1
        self.max_race_com = max(self.max_race_com, self.mem_race_com)

        # checkpoint bonus
        if self.mem_race_com > self.checkpoints[self.current_checkpoint]:
            reward += 1.
            self.current_checkpoint += 1
            self.frames_since_chkpt = 0

        # reward for finishing race and set terminal
        if self.mem_race_com >= 4.0:
            # reward based on position
            reward = (13 - self.mem_race_pos) / 2
            terminal = True
            self.end_reason = "meta"
        # race has ended, reset
        elif self.mem_race_stage == 4:
            reward = -1
            terminal = True
            self.end_reason = "carrera_cerrada"
        # reset condition.
        elif self.frames_since_chkpt > 700:
            reward = -1.
            terminal = True
            self.end_reason = "atasco"

        self.frames_since_chkpt += 1

        return reward, terminal, trun

    def reward_fase1(self):
        """
        Phase 1 of ESTRATEGIA.md: advance without crashing or getting stuck. Called every frame.
        Penalties only count while racing (stage 2), never in the intro or countdown.
        Start thresholds come from the start probe; the start-boost one is provisional.
        """
        reward = 0.
        terminal = False
        trun = False

        self.get_mem_values()
        self.ep_length += 1
        rc = self.mem_race_com
        self.max_race_com = max(self.max_race_com, rc)
        racing = self.mem_race_stage == 2

        # start of the race: measure how much it advances in the first frames (to set the start thresholds)
        if racing and self.starts_before_race:
            if self.race_start_rc is None:
                self.race_start_rc = rc
            self.race_frames += 1
            if self.race_frames == START_CHECK_FRAMES and self.start_advance is None:
                self.start_advance = rc - self.race_start_rc
                if self.start_advance < F1_BAD_START_MAX:
                    reward += self.add_term("salida", F1_BAD_START)
                elif self.start_advance > F1_BOOST_START_MIN:
                    reward += self.add_term("salida", F1_BOOST_START)

        # progress to max: only pay when RaceCompletion beats the best of the episode
        if rc > self.best_rc:
            if racing:
                reward += self.add_term("progreso", F1_PROGRESS_K * (rc - self.best_rc))
            self.best_rc = rc
        # timeout: frames without a real gain (creeping along a wall does not count)
        if rc > self.timeout_ref + F1_TIMEOUT_MIN_GAIN:
            self.timeout_ref = rc
            self.frames_no_best = 0
        elif racing:
            self.frames_no_best += 1

        # not advancing (stopped, backwards, falling): small cost per frame
        if racing and rc <= self.prev_rc + 1e-6:
            reward += self.add_term("no_avanzar", F1_NO_ADVANCE)
        # agent's own on-track pace (reference for offroad excursions); lap-line jumps of RaceCompletion are skipped
        delta_rc = rc - self.prev_rc
        if racing and not self.in_offroad and not self.mem_touching_offroad and abs(delta_rc) < 0.01:
            self.v_track += (delta_rc - self.v_track) / F1_V_REF_FRAMES
        self.prev_rc = rc

        # wall: once per hit; scraping along a wall flickers the bit, so a new hit needs a gap without wall first
        wall = bool(self.mem_bf0 & BF0_WALL)
        if racing and wall and not self.prev_wall and self.frames_off_wall >= WALL_DEBOUNCE:
            reward += self.add_term("muro", F1_WALL)
            self.counts["choques_muro"] += 1
        self.frames_off_wall = 0 if wall else self.frames_off_wall + 1
        self.prev_wall = wall

        # fall off the track: once per fall; it also cancels an offroad excursion in progress
        falling = bool(self.mem_bf0 & BF0_FALLING)
        if racing and falling and not self.prev_falling:
            reward += self.add_term("caida", F1_FALL)
            self.counts["caidas"] += 1
            self.in_offroad = False
        self.prev_falling = falling

        # offroad excursion, judged on its result when it ends: compared with the agent's own on-track pace
        offroad = racing and not falling and self.mem_touching_offroad
        if offroad and not self.in_offroad:
            self.in_offroad = True
            self.offroad_frames = 0
            self.onroad_streak = 0
            self.offroad_rc0 = rc
        elif self.in_offroad:
            if offroad:
                # back on grass after a short on-road flicker: those frames belong to the excursion
                self.offroad_frames += self.onroad_streak + 1
                self.onroad_streak = 0
            else:
                if self.onroad_streak == 0:
                    self.offroad_rc_end = rc
                self.onroad_streak += 1
                if self.onroad_streak >= OFFROAD_DEBOUNCE:
                    self.in_offroad = False
                    self.counts["salidas_hierba"] += 1
                    v_ref = max(self.v_track, 1e-5)
                    frames_lost = self.offroad_frames - (self.offroad_rc_end - self.offroad_rc0) / v_ref
                    self.counts["frames_hierba"] += self.offroad_frames
                    if frames_lost > 0:
                        self.counts["salidas_hierba_malas"] += 1
                        reward += self.add_term("hierba", max(F1_OFFROAD_CAP, F1_OFFROAD_PER_FRAME_LOST * frames_lost))

        # hops and drifts: a hop must become a drift, and a drift pays when its mini-turbo fires
        mt = self.memory_tracker
        drifting = mt.drift_state > 0
        if racing and self.mem_bf0 & BF0_HOP_START and self.hop_pending is None:
            self.hop_pending = 0
            self.counts["saltos"] += 1
        if self.hop_pending is not None:
            if drifting:
                self.hop_pending = None
            else:
                self.hop_pending += 1
                if self.hop_pending >= HOP_WINDOW:
                    self.hop_pending = None
                    if racing:
                        reward += self.add_term("salto_inutil", F1_USELESS_HOP)
                        self.counts["saltos_inutiles"] += 1
        if racing and drifting and not self.prev_drifting:
            self.counts["derrapes"] += 1
        self.prev_drifting = drifting
        if racing and mt.mt_boost_timer > 0 and self.prev_mt_boost == 0:
            reward += self.add_term("miniturbo", F1_MINITURBO)
            self.counts["miniturbos"] += 1
        self.prev_mt_boost = mt.mt_boost_timer

        # end of the episode
        if rc >= 4.0:
            terminal = True
            self.end_reason = "meta"
        elif self.mem_race_stage == 4:
            terminal = True
            self.end_reason = "carrera_cerrada"
        elif self.frames_no_best > F1_TIMEOUT_FRAMES:
            # an excursion that ends in a timeout is not judged: the timeout already punishes it
            self.in_offroad = False
            reward += self.add_term("atasco", -1.)
            terminal = True
            self.end_reason = "atasco"

        return reward, terminal, trun

for i in range(4):
    await event.frameadvance()

env = DolphinInstance(id)

for i in range(8):
    await event.frameadvance()

(width, height, data) = await event.framedrawn()
img = Image.frombytes('RGB', (width, height), data, 'raw')

print("Processing init state...")
img = env.process_indiv_frame(img)
img = np.array([img for _ in range(env.frameskip)])

env.send_init_state(img)

print("Sent init state")

def my_callback():
    env.apply_action(env.applied_action)

event.on_frameadvance(my_callback)
# make sure we apply the action every single frame. Otherwise this can lead to some weird stuttering
# behaviour

reward = 0
terminal = False
trun = False

frames_pooled = 2
print("Starting Main Loop...")
# atari pools the most recent two frames, don't blame me why its so confusing
frame_data = np.zeros((frames_pooled, env.window_y, env.window_x), dtype=np.uint8)
while True:

    # get action from main Dolphin Script
    env.recieve_action()

    for i in range(env.frameskip):
        if i >= env.frameskip - frames_pooled:
            # get frame data
            (width, height, data) = await event.framedrawn()
            new_img = env.process_indiv_frame(Image.frombytes('RGB', (width, height), data, 'raw'))
            frame_data[i - frames_pooled] = new_img
        else:
            # no frame data, just skip frame
            await event.frameadvance()

        rewardN, terminalN, trunN = env.get_reward_terminal_trun()

        if not terminal and not trun:
            terminal = terminal or terminalN
            trun = trun or trunN
            reward += rewardN

        if terminal or trun:
            # send transition so we can carry going on while resetting
            new_img = Image.frombytes('RGB', (width, height), data, 'raw')
            new_img = env.process_indiv_frame(new_img)

            for i in range(frames_pooled):
                frame_data[i] = new_img

            new_img = env.process_frame(np.array(frame_data).copy())
            env.send_transition(reward, terminal, trun, new_img.copy())

            # add some time here or dolphin seems to freeze up sometimes
            for _ in range(2):
                await event.frameadvance()

            env.reset()

            for _ in range(1):
                await event.frameadvance()

            # reset frame_buffer
            env.reset_frame_buffer = True
            break

    if not (terminal or trun):
        new_img = env.process_frame(np.array(frame_data).copy())
        env.send_transition(reward, terminal, trun, new_img)

    reward = 0
    terminal = False
    trun = False
