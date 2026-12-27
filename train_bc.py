"""
Behavioral Cloning (DQfD-style) Pre-trainer for Mario Kart Wii BTR (ImpalaCNNLargeIQN).

Trains the Q-network on expert (state, action) pairs recorded by `record_rkg.py` using:
  1. Temperature-scaled Cross-Entropy on mean Q-values (matches expert actions)
  2. DQfD Large-Margin Loss: max_a [Q(s,a) + margin * I(a != a_E)] - Q(s, a_E)
  3. Mild Q-magnitude anchor so Q-values stay in the healthy BTR range (~0..5) for smooth
     subsequent Munchausen IQN fine-tuning via `BTR.py --resume`.

Usage:
    python train_bc.py --dataset ghosts/bc_dataset.npz --init_model "BTR_MarioKart2000M_envs2_mem_size524288/BTR_MarioKart80M_lr3e-05_env_steps_per_grad64.0_phase3_mem_size262144_9300k.model" --out bc_pretrained.model
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from BTR import ImpalaCNNLargeIQN, FactorizedNoisyLinear


def disable_noise(net):
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, FactorizedNoisyLinear):
                m.disable_noise()


def main():
    parser = argparse.ArgumentParser(description="DQfD-style Behavioral Cloning trainer for BTR.")
    parser.add_argument("--dataset", required=True, type=str, help="Path to .npz dataset from record_rkg.py")
    parser.add_argument("--init_model", type=str, default=None, help="Optional existing .model/.pt to warm-start")
    parser.add_argument("--out", type=str, default="bc_pretrained.model", help="Output .model path")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--margin", type=float, default=0.8, help="DQfD large-margin separation")
    parser.add_argument("--temp", type=float, default=0.25, help="Softmax temperature for CE loss")
    parser.add_argument("--layer_norm", type=int, default=1, help="Used only if --init_model is None")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = np.load(args.dataset)
    states = data["states"]    # (N, 4, 75, 140) uint8
    actions = data["actions"]  # (N,) int64
    n_total = len(actions)
    print(f"Loaded {n_total:,} expert transitions from {args.dataset} (shape={states.shape})")

    # Deterministic 90/10 train/val split
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_total)
    n_val = max(1, int(0.1 * n_total))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    # Inspect init model to auto-match layer_norm & architecture
    layer_norm = bool(args.layer_norm)
    model_size, linear_size, spectral, num_tau, ncos = 2, 512, True, 8, 64
    init_sd = None
    if args.init_model:
        loaded = torch.load(args.init_model, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict) and "net" in loaded:
            init_sd = loaded["net"]
            cfg = loaded.get("config", {})
            layer_norm = bool(cfg.get("layer_norm", 0))
            model_size = float(cfg.get("model_size", 2))
            linear_size = int(cfg.get("linear_size", 512))
            spectral = bool(cfg.get("spectral", 1))
            num_tau = int(cfg.get("taus", 8))
            ncos = int(cfg.get("ncos", 64))
        else:
            init_sd = loaded
            layer_norm = any("LN_V" in k or "LN_A" in k for k in init_sd.keys())
        print(f"Warm-starting from {args.init_model} (auto-detected layer_norm={layer_norm})")

    net = ImpalaCNNLargeIQN(
        in_depth=states.shape[1],
        actions=40,
        model_size=model_size,
        spectral=spectral,
        device=device,
        num_tau=num_tau,
        linear_size=linear_size,
        ncos=ncos,
        layer_norm=layer_norm,
    )
    if init_sd is not None:
        net.load_state_dict(init_sd)
    # Keep noise disabled during supervised BC so mu weights learn cleanly
    disable_noise(net)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None

    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_val_acc = -1.0
    best_sd = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        net.train()
        disable_noise(net)
        rng.shuffle(train_idx)

        tr_loss = 0.0
        tr_correct = 0
        tr_seen = 0

        for start in range(0, len(train_idx), args.bs):
            b_idx = train_idx[start:start + args.bs]
            s_b = torch.from_numpy(states[b_idx]).to(device, non_blocking=True)
            a_b = torch.from_numpy(actions[b_idx]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                quantiles, _ = net(s_b)
            q = quantiles.float().mean(dim=1)  # (B, 40)

            # 1) Cross-entropy loss on temperature-scaled Q-values
            ce_loss = F.cross_entropy(q / args.temp, a_b)

            # 2) DQfD large-margin loss: push expert action Q above all other actions by `margin`
            one_hot = F.one_hot(a_b, num_classes=40).float()
            margin_mat = (1.0 - one_hot) * args.margin
            q_expert = q.gather(1, a_b.unsqueeze(1)).squeeze(1)
            margin_loss = ((q + margin_mat).max(dim=1).values - q_expert).mean()

            # 3) Gentle Q-scale anchor around ~3.0 (keeps Q-values calibrated for BTR Munchausen)
            anchor_loss = 0.02 * ((q_expert - 3.0) ** 2).mean()

            loss = ce_loss + margin_loss + anchor_loss

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                optimizer.step()

            tr_loss += float(loss.detach()) * len(b_idx)
            tr_correct += int((q.argmax(dim=1) == a_b).sum().item())
            tr_seen += len(b_idx)

        scheduler.step()

        # Validation pass
        net.eval()
        disable_noise(net)
        val_top1 = 0
        val_top3 = 0
        val_q_mean = 0.0
        with torch.no_grad():
            for start in range(0, len(val_idx), args.bs):
                b_idx = val_idx[start:start + args.bs]
                s_b = torch.from_numpy(states[b_idx]).to(device, non_blocking=True)
                a_b = torch.from_numpy(actions[b_idx]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    quantiles, _ = net(s_b)
                q = quantiles.float().mean(dim=1)
                val_top1 += int((q.argmax(dim=1) == a_b).sum().item())
                top3 = q.topk(3, dim=1).indices
                val_top3 += int((top3 == a_b.unsqueeze(1)).any(dim=1).sum().item())
                val_q_mean += float(q.mean().item()) * len(b_idx)

        val_acc1 = 100.0 * val_top1 / len(val_idx)
        val_acc3 = 100.0 * val_top3 / len(val_idx)
        tr_acc1 = 100.0 * tr_correct / max(1, tr_seen)
        val_q_mean /= len(val_idx)

        if val_acc1 > best_val_acc:
            best_val_acc = val_acc1
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        print(f"Epoch {epoch:2d}/{args.epochs} | loss={tr_loss/tr_seen:.3f} | "
              f"tr_acc1={tr_acc1:5.1f}% | val_acc1={val_acc1:5.1f}% | val_acc3={val_acc3:5.1f}% | "
              f"q_mean={val_q_mean:.2f} | {time.time()-t0:.0f}s", flush=True)

    if best_sd is not None:
        net.load_state_dict(best_sd)

    # Save .model (directly loadable by eval_savestates.py, BTR_test.py, and BTR.py --resume)
    out_path = args.out
    if not out_path.endswith(".model"):
        out_path += ".model"
    torch.save(net.state_dict(), out_path)
    print(f"\nSaved best BC model (val_acc1={best_val_acc:.1f}%) to: {out_path}")
    print(f"Test greedily with:\n  python eval_savestates.py --model_path \"{out_path}\"")
    print(f"Fine-tune with BTR:\n  python BTR.py --envs 4 --mem_size 262144 --phase 3 --env_steps_per_grad 64 --lr 3e-5 --resume_eps 0.02 --resume \"{out_path}\"")


if __name__ == "__main__":
    main()
