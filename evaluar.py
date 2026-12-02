"""
Evalúa un modelo guardado SIN exploración (ni acciones al azar ni ruido de la red), desde cada savestate.

Puede correr a la vez que un entreno: usa su propia carpeta (evaluacion/), su propio Dolphin, otro puerto
y otra memoria compartida. Aunque la política no tiene azar, las partidas no salen idénticas (el momento
en que llega cada acción a Dolphin varía un poco), así que se juegan varias por savestate.

Uso:
    python evaluar.py                      # último modelo del entreno más reciente
    python evaluar.py --modelo RUTA.model  # un modelo concreto

Guarda en la carpeta del entreno:
    evaluaciones.csv           una fila por evaluación (resumen)
    evaluacion_partidas.csv    una fila por partida evaluada
    tensorboard/evaluacion/    las mismas cifras, para verlas en TensorBoard
"""
import argparse
import csv
import datetime
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # code (DolphinScript.py, BTR.py) comes from here
RES = ROOT  # Dolphin, savestates, ROM and trainings; --recursos changes it
INSTANCE = RES / "evaluacion"
STEPS_PER_SAVE = 250000  # BTR.py guarda el modelo cada 250k pasos y lo nombra _<n>M (n = pasos // 250k)


def parse_args():
    p = argparse.ArgumentParser(description="Evalúa un modelo sin exploración.")
    p.add_argument("--modelo", type=str, default=None,
                   help="Ruta del .model. Por defecto, el último del entreno más reciente.")
    p.add_argument("--repeticiones", type=int, default=3,
                   help="Partidas por savestate (no salen idénticas aunque no haya azar).")
    p.add_argument("--puerto", type=int, default=26400, help="Puerto base, distinto del del entreno (26330).")
    p.add_argument("--recursos", type=str, default=None,
                   help="Carpeta con dolphin0, MarioKartSaveStates, game y los entrenos, si no es la de este script "
                        "(por ejemplo, para probar el código de otra rama).")
    p.add_argument("--max_partidas", type=int, default=None,
                   help="Parar tras este número de partidas (para pruebas rápidas).")
    p.add_argument("--sonda", choices=["drift", "start"], default=None,
                   help="Solo para buscar direcciones de memoria: mandos fijos en vez del agente y registro de "
                        "memoria en evaluacion/instance_info/probe.csv.")
    p.add_argument("--prueba", action="store_true",
                   help="No guardar nada (para probar código sin mezclarlo con las evaluaciones del entreno).")
    p.add_argument("--fase", type=int, default=0,
                   help="Recompensa con la que se puntúa: 0 = la original del repo, 1-4 = fases de ESTRATEGIA.md.")
    # arquitectura: tiene que coincidir con la del entreno (estos son los valores de serie de BTR.py)
    p.add_argument("--model_size", type=float, default=2)
    p.add_argument("--linear_size", type=int, default=512)
    p.add_argument("--taus", type=int, default=8)
    p.add_argument("--ncos", type=int, default=64)
    p.add_argument("--maxpool_size", type=int, default=6)
    p.add_argument("--spectral", type=int, default=1)
    p.add_argument("--layer_norm", type=int, default=0)
    return p.parse_args()


def latest_model():
    runs = [d for d in RES.glob("BTR_*") if d.is_dir() and any(d.glob("*.model"))]
    if not runs:
        sys.exit("No hay ningún modelo guardado todavía (se guarda cada 250.000 pasos).")
    run = max(runs, key=lambda d: max(m.stat().st_mtime for m in d.glob("*.model")))
    return max(run.glob("*.model"), key=lambda m: m.stat().st_mtime)


def model_steps(model_path):
    m = re.search(r"_(\d+)M\.model$", model_path.name)
    return int(m.group(1)) * STEPS_PER_SAVE if m else None


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_instance():
    """Carpeta propia para la evaluación: script, savestates y una copia de Dolphin."""
    INSTANCE.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "DolphinScript.py", INSTANCE / "DolphinScript.py")
    if not (INSTANCE / "MarioKartSaveStates").exists():
        shutil.copytree(RES / "MarioKartSaveStates", INSTANCE / "MarioKartSaveStates", copy_function=link_or_copy)
    if not (INSTANCE / "dolphin0").exists():
        print("Copiando Dolphin para la evaluación (solo la primera vez)...")
        try:
            # WiiSD.raw y play_rec.dat los tiene abiertos el Dolphin del entreno; Dolphin los crea si faltan
            shutil.copytree(RES / "dolphin0", INSTANCE / "dolphin0",
                            ignore=shutil.ignore_patterns("Cache", "Logs", "Dump", "ScreenShots", "StateSaves",
                                                          "logg.txt", "WiiSD.raw", "play_rec.dat"))
        except shutil.Error as e:
            # algún otro fichero en uso: se copia todo lo demás y se avisa
            for src, _, why in e.args[0]:
                print(f"  No se ha copiado {src}: {why}")
    return sorted(f.name for f in (INSTANCE / "MarioKartSaveStates").rglob("*") if f.is_file() and ".s" in f.name)


def kill_eval_dolphins():
    """Cierra solo los Dolphin de la carpeta de evaluación, nunca los del entreno."""
    import psutil
    for proc in psutil.process_iter(["name", "exe"]):
        try:
            exe = proc.info["exe"] or ""
            if proc.info["name"] == "Dolphin.exe" and Path(exe).resolve().is_relative_to(INSTANCE):
                proc.kill()
        except (psutil.Error, OSError, ValueError):
            pass


def main():
    args = parse_args()
    global RES, INSTANCE
    if args.recursos:
        RES = Path(args.recursos).resolve()
        INSTANCE = RES / "evaluacion"
    model_path = Path(args.modelo).resolve() if args.modelo else latest_model()
    run_dir = model_path.parent
    steps = model_steps(model_path)
    savestates = prepare_instance()
    target = len(savestates) * args.repeticiones
    if args.max_partidas:
        target = min(target, args.max_partidas)
    print(f"Modelo: {model_path.name}" + (f" (paso {steps:,})".replace(",", ".") if steps else ""))
    print(f"Partidas: {target} ({len(savestates)} savestates × {args.repeticiones})\n")

    # DolphinEnv escribe sus ficheros de control en el directorio actual al importarse
    os.chdir(INSTANCE)
    import torch
    from DolphinEnv import DolphinEnv
    from BTR import Agent

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = None
    results = []
    probe_flag = INSTANCE / "instance_info" / "probe.txt"
    probe_flag.parent.mkdir(exist_ok=True)
    if args.sonda:
        probe_flag.write_text(args.sonda)
    elif probe_flag.exists():
        probe_flag.unlink()
    try:
        env = DolphinEnv(1, project_folder=INSTANCE, games_folder=RES / "game",
                         port_base=args.puerto, shm_name="eval_shm", savestate_order="cycle", fase=args.fase)
        agent = Agent(n_actions=env.action_space[0].n, input_dims=[4, 75, 140], device=device, num_envs=1,
                      agent_name="evaluacion", total_frames=1, testing=True, batch_size=32,
                      maxpool_size=args.maxpool_size, spectral=args.spectral, taus=args.taus,
                      model_size=args.model_size, linear_size=args.linear_size, ncos=args.ncos,
                      layer_norm=args.layer_norm, imagex=140, imagey=75, max_mem_size=4096)
        agent.load_models(str(model_path))
        # sin exploración: epsilon 0 (testing=True) y sin el ruido de las capas ruidosas
        agent.eval_mode = True
        agent.disable_noise(agent.net)

        obs, _ = env.reset()
        score = 0.
        t0 = time.time()
        while len(results) < target:
            action = agent.choose_action(obs)
            env.step_async(action)
            obs, reward, done, trun, info = env.step_wait()
            if info["Ignore"][0]:
                continue
            score += float(reward[0])
            if done[0] or trun[0]:
                ep = info["ep_info"][0] or {}
                rc = ep.get("race_completion_max")
                rc0 = ep.get("race_completion_inicio")
                row = {
                    "savestate": ep.get("savestate", "?"),
                    "fin": ep.get("fin", "?"),
                    "puntuacion": round(score, 2),
                    # hasta dónde llega en la carrera (0 = salida, 3 = meta)
                    "vueltas": None if rc is None else round(min(3., max(0., rc - 1.)), 2),
                    # cuánto avanza desde donde empieza el savestate
                    "avance": None if rc is None or rc0 is None else round(max(0., rc - rc0), 2),
                    "posicion": ep.get("posicion"),
                    "segundos_juego": None if ep.get("frames") is None else round(ep["frames"] / 60, 1),
                    "choques_muro": ep.get("choques_muro"),
                    "caidas": ep.get("caidas"),
                    "salidas_hierba": ep.get("salidas_hierba"),
                    "salidas_hierba_malas": ep.get("salidas_hierba_malas"),
                    "frames_hierba": ep.get("frames_hierba"),
                    "frames_por_vuelta_ref": ep.get("frames_por_vuelta_ref"),
                    "avance_salida": ep.get("avance_salida"),
                    "saltos_inutiles": ep.get("saltos_inutiles"),
                    "derrapes": ep.get("derrapes"),
                    "miniturbos": ep.get("miniturbos"),
                    "terminos": ep.get("terminos") or "",
                }
                results.append(row)
                print(f"  {len(results):>2}/{target}  {row['savestate']:<12} {row['fin']:<16} "
                      f"puntuación {row['puntuacion']:>6}  llega a vuelta {row['vueltas']}  "
                      f"avanza {row['avance']}  posición {row['posicion']}  muro {row['choques_muro']}  "
                      f"hierba mala {row['salidas_hierba_malas']}/{row['salidas_hierba']} "
                      f"({row['frames_hierba']} frames, ref {row['frames_por_vuelta_ref']} frames/vuelta)  "
                      f"saltos inútiles {row['saltos_inutiles']}  derrapes {row['derrapes']}  "
                      f"miniturbos {row['miniturbos']}",
                      flush=True)
                if row["terminos"]:
                    print(f"        recompensa por término: {row['terminos']}", flush=True)
                score = 0.
        print(f"\nTerminado en {time.time() - t0:.0f} s.")
    finally:
        if probe_flag.exists():
            probe_flag.unlink()
        kill_eval_dolphins()
        if env is not None:
            try:
                env.shm.close()
                env.shm.unlink()
            except Exception:
                pass

    # ---- resumen ----
    n = len(results)
    if n == 0 or args.sonda or args.prueba:
        # a probe drives with fixed inputs: its results say nothing about the model
        return
    meta = [r for r in results if r["fin"] == "meta"]
    summary = {
        "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
        "modelo": model_path.name,
        "pasos": steps if steps is not None else "",
        "partidas": n,
        "puntuacion_media": round(sum(r["puntuacion"] for r in results) / n, 2),
        "pct_meta": round(100 * len(meta) / n, 1),
        "pct_victorias": round(100 * sum(1 for r in meta if r["posicion"] == 1) / n, 1),
        "posicion_media_meta": round(sum(r["posicion"] for r in meta) / len(meta), 2) if meta else "",
        "pct_atasco": round(100 * sum(1 for r in results if r["fin"] == "atasco") / n, 1),
        "vueltas_media": round(sum(r["vueltas"] or 0 for r in results) / n, 2),
        "avance_medio": round(sum(r["avance"] or 0 for r in results) / n, 2),
        "fase": args.fase,
    }
    laps = sum(r["avance"] or 0 for r in results)
    summary["choques_muro_por_vuelta"] = round(sum(r["choques_muro"] or 0 for r in results) / laps, 2) if laps > 0 else ""
    print("\nResumen")
    for k in ("puntuacion_media", "vueltas_media", "avance_medio", "pct_meta", "pct_victorias",
              "posicion_media_meta", "pct_atasco", "choques_muro_por_vuelta"):
        print(f"  {k:<20} {summary[k]}")

    def append_csv(path, rows):
        # rewrites the file so that columns added in newer versions of this script still line up
        old = []
        if path.exists() and path.stat().st_size > 0:
            with open(path, newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
        fields = []
        for r in old + rows:
            fields += [k for k in r.keys() if k not in fields]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(old + rows)

    append_csv(run_dir / "evaluaciones.csv", [summary])
    append_csv(run_dir / "evaluacion_partidas.csv",
               [{"fecha": summary["fecha"], "modelo": model_path.name, "pasos": summary["pasos"], **r} for r in results])
    print(f"\nGuardado en {run_dir / 'evaluaciones.csv'}")

    if steps is not None:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(log_dir=str(run_dir / "tensorboard" / "evaluacion"))
            for k in ("puntuacion_media", "vueltas_media", "avance_medio", "pct_meta", "pct_victorias", "pct_atasco"):
                tb.add_scalar(f"evaluacion/{k}", summary[k], steps)
            tb.close()
        except ImportError:
            pass


if __name__ == "__main__":
    main()
