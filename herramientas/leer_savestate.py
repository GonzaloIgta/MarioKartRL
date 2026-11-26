"""Lee la memoria de un savestate de Dolphin (formato LZ4, Dolphin >= 2412) de Mario Kart Wii PAL
y muestra datos de la carrera. No necesita Dolphin. Requiere: pip install lz4
Uso: python leer_savestate.py MarioKartSaveStates/RMCP01.s01 [mas ficheros...]
"""
import sys, struct, lz4.block

def cargar(path):
    d = open(path, 'rb').read()
    vlen = struct.unpack_from('<I', d, 0x1c)[0]
    off = 0x20 + vlen
    _ver, comp, _poff, usize = struct.unpack_from('<HHIQ', d, off)
    assert comp == 1, "solo savestates comprimidos con LZ4"
    p, out = off + 16, bytearray()
    while len(out) < usize:
        n = struct.unpack_from('<i', d, p)[0]; p += 4
        out += lz4.block.decompress(d[p:p + n], uncompressed_size=min(0x7E000000, usize - len(out))); p += n
    return bytes(out)

def buscar_mem1(buf):
    i = 0
    while True:
        i = buf.find(b'RMCP01', i)
        if i < 0: raise SystemExit("no encuentro MEM1")
        if i + 0x1800000 <= len(buf):
            v = struct.unpack_from('>I', buf, i + 0x9BD730)[0]
            if 0x80000000 <= v < 0x81800000: return i
        i += 1

class Mem:
    def __init__(s, b, base): s.b, s.base = b, base
    def _o(s, a): return s.base + (a - 0x80000000)
    def u32(s, a): return struct.unpack_from('>I', s.b, s._o(a))[0]
    def u16(s, a): return struct.unpack_from('>H', s.b, s._o(a))[0]
    def u8(s, a): return s.b[s._o(a)]
    def f32(s, a): return struct.unpack_from('>f', s.b, s._o(a))[0]
    def ptr(s, base, offs):  # igual que resolve_address de DolphinScript.py
        cur = s.u32(base)
        for o in offs[:-1]: cur = s.u32(cur + o)
        return cur + offs[-1]

for path in sys.argv[1:]:
    buf = cargar(path); m = Mem(buf, buscar_mem1(buf))
    rm = m.u32(0x809BD730); players = m.u32(rm + 0xC)
    print(f"== {path}")
    print(f"  stage={m.u32(rm + 0x28)} (0 intro, 1 cuenta atras, 2 carrera, 4 acabada)  frames de carrera={m.u32(rm + 0x20)}")
    for k in range(12):
        rp = m.u32(players + 4 * k)
        kart = m.u32(m.u32(m.u32(0x809C18F8) + 0x20) + 4 * k)
        pp = m.u32(kart); st = m.u32(pp + 0x4)
        dmg = m.u32(m.u32(pp + 0x2C) + 0x1C)
        ip = m.u32(m.u32(0x809C3618) + 0x14) + 0x248 * k
        quien = "AGENTE" if k == 0 else f"CPU {k:2d}"
        print(f"  {quien}: compl={m.f32(rp + 0xC):.3f} max={m.f32(rp + 0x10):.3f} pos={m.u8(rp + 0x20):2d} "
              f"vuelta={m.u16(rp + 0x24)} maxVuelta={m.u8(rp + 0x26)} bf0={m.u32(st + 4):#010x} bf1={m.u32(st + 8):#010x} "
              f"dano={dmg:#x} objeto={m.u32(ip + 0x8C)} cantidad={m.u32(ip + 0x90)}")
