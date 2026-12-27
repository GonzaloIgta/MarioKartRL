r"""
Dolphin helper script: automatically saves `ghosts/tt_start.s01` the moment you enter
Luigi Circuit Time Trial (stage == 0, intro camera pan before Lakitu countdown).

Launch from PowerShell:
    .\dolphin0\Dolphin.exe --no-python-subinterpreters --config=Dolphin.Core.EmulationSpeed=1.0 --script "C:\Users\Usuario\Desktop\MarioKartRL\capture_tt_savestate.py" --exec="C:\Users\Usuario\Desktop\MarioKartRL\game\mkw.rvz"
"""
import inspect
import os
from pathlib import Path
from dolphin import event, memory, savestate

script_dir = Path(os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe()))))
out_path = script_dir / "ghosts" / "tt_start.s01"
out_path.parent.mkdir(exist_ok=True)

print("===========================================================")
print("Navega con FLECHAS y X (Aceptar) hasta:")
print("  Un jugador -> Contrarreloj -> Circuito de Luigi")
print("  -> Funky Kong -> Moto Bowser -> Manual -> Correr en solitario")
print("En cuanto cargue el circuito, se guardara tt_start.s01 SOLO!")
print("===========================================================")

saved = False
intro_frames = 0

while not saved:
    await event.frameadvance()
    rm = memory.read_u32(0x809BD730)
    if 0x80000000 <= rm < 0x81800000:
        stage = memory.read_u32(rm + 0x28)
        if stage == 0:
            intro_frames += 1
            # Wait 30 frames into intro so all RaceManager/Kart pointers are fully initialized
            if intro_frames >= 30:
                savestate.save_to_file(str(out_path))
                print(f"\n[OK] SAVESTATE GUARDADO AUTOMATICAMENTE EN: {out_path}")
                print("Ya puedes cerrar esta ventana de Dolphin!")
                saved = True
        else:
            intro_frames = 0
