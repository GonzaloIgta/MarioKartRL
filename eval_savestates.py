"""Greedy per-savestate evaluation + action-histogram diagnostic for Mario Kart Wii BTR models."""
import argparse
import csv
import datetime
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from BTR import Agent
from DolphinEnv import DolphinEnv


STICK_X_VALUES = [-1.0, -0.4, 0.0, 0.4, 1.0]


def decode_action(a):
    stick_idx = a // 8
    rem = a % 8
    r_idx = rem // 4
    rem = rem % 4
    up_idx = rem // 2
    l_idx = rem % 2
    return STICK_X_VALUES[stick_idx], bool(r_idx), bool(up_idx), bool(l_idx)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a BTR model greedily on every savestate.")
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--phase", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model_path = os.path.abspath(args.model_path)

    loaded = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(loaded, dict) and "net" in loaded:
        state_dict = loaded["net"]
        cfg = loaded.get("config", {})
        layer_norm = int(cfg.get("layer_norm", 0))
        model_size = float(cfg.get("model_size", 2))
        linear_size = int(cfg.get("linear_size", 512))
        spectral = int(cfg.get("spectral", 1))
        taus = int(cfg.get("taus", 8))
        ncos = int(cfg.get("ncos", 64))
        framestack = int(cfg.get("framestack", 4))
    else:
        state_dict = loaded
        has_ln = any("LN_V" in k or "LN_A" in k for k in state_dict.keys())
        layer_norm = 1 if has_ln else 0
        model_size, linear_size, spectral, taus, ncos, framestack = 2, 512, 1, 8, 64, 4

    ss_dir = Path(__file__).resolve().parent / "MarioKartSaveStates"
    savestates = sorted([p.name for p in ss_dir.rglob("*") if p.is_file() and ".s" in p.name])
    if not savestates:
        raise FileNotFoundError(f"No savestates found in {ss_dir}")

    print(f"Model: {os.path.basename(model_path)} (layer_norm={layer_norm}, device={device})")
    print(f"Savestates ({len(savestates)}): {', '.join(savestates)}\n")

    # Boot Dolphin directly on savestates[0], then queue savestates[1] for the first reset
    env = DolphinEnv(num_envs=1, phase=args.phase, random_start_frames=0, savestate=savestates[0])
    if len(savestates) > 1:
        env.set_phase_config(args.phase, random_start_frames=0, savestate=savestates[1])

    agent = Agent(
        n_actions=env.action_space[0].n,
        input_dims=[framestack, 75, 140],
        device=device,
        num_envs=1,
        agent_name="eval",
        total_frames=1000,
        testing=True,
        spectral=spectral,
        taus=taus,
        model_size=model_size,
        linear_size=linear_size,
        ncos=ncos,
        framestack=framestack,
        layer_norm=layer_norm,
        imagex=140,
        imagey=75,
        eval_only=True,
    )
    agent.net.load_state_dict(state_dict)
    agent.tgt_net.load_state_dict(state_dict)
    agent.net.eval()
    agent.eval_mode = True
    agent.disable_noise(agent.net)

    results = []
    action_counts = Counter()
    r_count = up_count = l_count = total_actions = 0
    stick_counts = Counter()

    try:
        obs, _ = env.reset()
        target_idx = 0

        ep_score = 0.0
        ep_actions = []

        while target_idx < len(savestates):
            action = agent.choose_action(obs)
            a_int = int(action[0].item())
            env.step_async(action)
            obs_, reward, done_, trun_, info = env.step_wait()

            if not info["Ignore"][0]:
                ep_score += float(reward[0])
                ep_actions.append(a_int)

            obs = obs_

            if done_[0] or trun_[0]:
                ep_info = (info.get("ep_info") or [None])[0] or {}
                ss_name = ep_info.get("savestate", "?")
                # If this matches the savestate we want, record it; otherwise discard boot episode
                if ss_name == savestates[target_idx]:
                    for a in ep_actions:
                        action_counts[a] += 1
                        sx, r, u, l = decode_action(a)
                        stick_counts[sx] += 1
                        r_count += int(r)
                        up_count += int(u)
                        l_count += int(l)
                        total_actions += 1

                    row = {
                        "savestate": ss_name,
                        "fin": ep_info.get("end_reason", "unknown"),
                        "puntuacion": round(ep_score, 2),
                        "vueltas": round(float(ep_info.get("laps_gained", 0.0)), 2),
                        "max_com": round(float(ep_info.get("max_race_com", 0.0)), 2),
                        "posicion": int(ep_info.get("race_pos", 12)),
                        "muros": int(ep_info.get("wall_hits", 0)),
                        "segundos": round(float(ep_info.get("ep_frames", 0)) / 60.0, 1),
                    }
                    results.append(row)
                    print(
                        f"  {row['savestate']:10s} | fin={row['fin']:11s} | pos={row['posicion']:2d}º | "
                        f"vueltas={row['vueltas']:.2f} (max={row['max_com']:.2f}) | "
                        f"muros={row['muros']:2d} | score={row['puntuacion']:6.2f} | {row['segundos']:5.1f}s",
                        flush=True,
                    )
                    target_idx += 1
                    # Schedule next savestate for the upcoming reset (note: reset runs right after done)
                    # Wait: DolphinScript already called reset() right after sending done, so the NEXT
                    # episode is already running whatever was in phase_config.json before done!
                    if target_idx + 1 < len(savestates):
                        env.set_phase_config(args.phase, random_start_frames=0, savestate=savestates[target_idx + 1])
                else:
                    # Boot episode had a different savestate; ensure target_idx is queued next
                    env.set_phase_config(args.phase, random_start_frames=0, savestate=savestates[target_idx])

                ep_score = 0.0
                ep_actions = []

    except KeyboardInterrupt:
        print("\nEvaluación interrumpida.")
    finally:
        # Clear forced savestate so normal training resumes with random savestates
        env.set_phase_config(args.phase, random_start_frames=8, savestate=None)
        env.close()

    if not results:
        print("No se completó ningún episodio.")
        return

    n = len(results)
    fin_pct = 100.0 * sum(1 for r in results if r["fin"] == "finish") / n
    win_pct = 100.0 * sum(1 for r in results if r["fin"] == "finish" and r["posicion"] == 1) / n
    to_pct = 100.0 * sum(1 for r in results if r["fin"] == "timeout") / n
    avg_pos = sum(r["posicion"] for r in results) / n
    avg_laps = sum(r["vueltas"] for r in results) / n
    avg_walls = sum(r["muros"] for r in results) / n
    avg_score = sum(r["puntuacion"] for r in results) / n

    print("\n" + "=" * 76)
    print(f"RESUMEN GREEDY ({n} savestates) — {os.path.basename(model_path)}")
    print(f"  Metas: {fin_pct:.1f}% | Victorias: {win_pct:.1f}% | Atascos: {to_pct:.1f}%")
    print(f"  Posición media: {avg_pos:.2f}º | Vueltas: {avg_laps:.2f} | Muros/carrera: {avg_walls:.1f} | Score: {avg_score:.2f}")
    if total_actions > 0:
        print("\nDIAGNÓSTICO DE ACCIONES:")
        print(f"  R (salto/derrape): {100*r_count/total_actions:5.1f}% | "
              f"Up (caballito/truco): {100*up_count/total_actions:5.1f}% | "
              f"L (objeto): {100*l_count/total_actions:5.1f}%")
        stick_str = " | ".join(f"{sx:+.1f}: {100*stick_counts[sx]/total_actions:4.1f}%" for sx in STICK_X_VALUES)
        print(f"  StickX: {stick_str}")
        top5 = action_counts.most_common(5)
        top_str = ", ".join(f"a={a}({100*c/total_actions:.1f}% {decode_action(a)})" for a, c in top5)
        print(f"  Top 5 acciones: {top_str}")
    print("=" * 76)

    out_csv = args.out_csv or os.path.join(os.path.dirname(model_path), "evaluacion_greedy_actual.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fecha", "modelo", "savestate", "fin", "posicion", "vueltas", "max_com", "muros", "puntuacion", "segundos"])
        w.writeheader()
        now = datetime.datetime.now().isoformat(timespec="seconds")
        for r in results:
            w.writerow({"fecha": now, "modelo": os.path.basename(model_path), **r})
    print(f"CSV guardado en: {out_csv}")


if __name__ == "__main__":
    main()
