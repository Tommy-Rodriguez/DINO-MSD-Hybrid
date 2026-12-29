"""micro_bench.py — 5-second per-op GPU timer."""
import sys, time, torch, torch.nn.functional as F
sys.path.insert(0, "/content")
import train_dino_sdr as M

device = "cuda"
B, N, D = 32, 1024, 768
m = M.RestorativeTransformerAD(D, D, 32, hidden_dim=384, depth=4, num_heads=6, use_attention=True).to(device)
fl = torch.randn(B, N, D, device=device, dtype=torch.bfloat16)
fh = torch.randn(B, N, D, device=device, dtype=torch.bfloat16)
sm = (torch.rand(B, N, device=device) < 0.05).float()

# Warmup
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    rl, rh, bm = m(fl.float(), fh.float(), apply_block_mask=True)
    l = M.hard_mining_restoration_loss(rl, fl.float(), bm)
l.backward()
torch.cuda.synchronize()

def bench(name, fn, iters=10):
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    print(f"{name:35s}: {(time.time()-t0)/iters*1000:7.2f} ms/iter", flush=True)

bench("1. forward(bf16)", lambda: m(fl.float(), fh.float(), apply_block_mask=True))
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    rl, rh, bm = m(fl.float(), fh.float(), apply_block_mask=True)
bench("2. hard_mining_loss (topk)", lambda: M.hard_mining_restoration_loss(rl, fl.float(), bm))
bench("3. quantile instead of topk", lambda: torch.quantile(torch.rand(B*N, device=device), 0.88))
bench("4. sort instead of topk", lambda: torch.sort(torch.rand(B*N, device=device))[0][int(B*N*0.88)])
bench("5. adapt_tokens", lambda: m.adapt_tokens(fl.float(), fh.float()))

def full_step():
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rl1, rh1, bm1 = m(fl.float(), fh.float(), apply_block_mask=True)
        loss = M.hard_mining_restoration_loss(rl1, fl.float(), bm1) + M.hard_mining_restoration_loss(rh1, fh.float(), bm1)
    loss.backward()

bench("6. full fwd+bwd (1 view)", full_step)
print("CUDA mem_get_info free GB:", torch.cuda.mem_get_info()[0] / 1e9)
