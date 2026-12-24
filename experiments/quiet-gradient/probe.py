import math, torch, torch2fmodel as twof
torch.set_num_threads(2)
N, SR = 48000, 48000
t = torch.arange(N, dtype=torch.float64) / SR
def noise(seed): return torch.randn(N, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
def lowpass(x, hz):
    X = torch.fft.rfft(x); X[torch.fft.rfftfreq(N, 1 / SR) > hz] = 0
    return torch.fft.irfft(X, N)
def run(p, r, dtype=torch.float64):
    p = p.to(dtype).clone().requires_grad_()
    d = twof.two_f_model_details(reference=r.to(dtype), degraded=p)
    g, = torch.autograd.grad(d.raw, p)
    return d, g
def raw(p, r): return twof.two_f_model_details(reference=r, degraded=p).raw.item()
def fd(p, r, g, v):
    """Best centered difference over step sizes; error relative to sum |g v|."""
    scale = (g * v).abs().sum().item(); an = (g * v).sum().item()
    if scale == 0:
        return max(abs(raw(p + h * v, r) - raw(p - h * v, r)) / (2 * h) for h in (1e-3, 1e-5)), an, float("nan")
    errs = []
    for h in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
        num = (raw(p + h * v, r) - raw(p - h * v, r)) / (2 * h)
        errs.append((abs(num - an) / scale, num, h))
    e, num, h = min(errs)
    return num, an, e
def report(name, p, r, seed=7):
    d, g = run(p, r)
    d32, g32 = run(p, r, torch.float32)
    rms = p.pow(2).mean().sqrt().item()
    line = (f"{name:34s} raw={d.raw.item():10.4f} clip={d.clipped.item():8.3f} finite={torch.isfinite(g).all().item()}/{torch.isfinite(g32).all().item()} "
            f"nz={g.count_nonzero().item():6d} norm={g.norm().item():.3e} max={g.abs().max().item():.3e} norm*rms={g.norm().item()*rms*math.sqrt(N):.3e} "
            f"raw32={d32.raw.item():.4f} norm32={g32.double().norm().item():.3e}")
    for label, v in (("noise", noise(seed) * rms), ("gain", p), ("toref", r - p)):
        if v.abs().sum() == 0: continue
        num, an, e = fd(p, r, g, v)
        line += f" | {label}: ad={an:.4e} fd={num:.4e} err={e:.1e}"
    print(line, flush=True)

for seed in (11, 12, 13):
    ref = (0.1 * noise(seed)).clamp(-1, 1)
    music = sum(0.08 / k * torch.sin(2 * math.pi * 220 * k * t + k) for k in range(1, 30)) * (0.6 + 0.4 * torch.sin(2 * math.pi * 4 * t)) + 0.003 * noise(seed + 100)
    deg = 0.01 * noise(seed + 200)
    print(f"--- seed {seed}: level sweep, target noise / harmonic; prediction = scaled (target + noise)")
    for rn, r in (("noise", ref), ("harm", music)):
        base = r + deg
        for db in (0, -20, -40, -60, -80, -100, -120, -140, -160, -180, -200, -220, -260):
            report(f"{rn} pred {db} dB", base * 10 ** (db / 20), r)
    print(f"--- seed {seed}: independent noise prediction, level sweep")
    for db in (0, -40, -80, -120, -160, -200):
        report(f"indep {db} dB", 0.1 * noise(seed + 300) * 10 ** (db / 20), ref)
    print(f"--- seed {seed}: band limits")
    for rn, r in (("noise", ref), ("harm", music)):
        for hz in (16000, 8000, 4000, 1000, 250, 50, 10):
            report(f"{rn} pred lowpass {hz}", lowpass(r + deg, hz), r)
        for hz in (4000, 16000):
            report(f"{rn} pred highpass {hz}", r - lowpass(r, hz), r)
        for hz in (4000, 16000):
            report(f"both lowpass {hz} ({rn})", lowpass(r + deg, hz), lowpass(r, hz))
    print(f"--- seed {seed}: silence and sparse")
    report("zero pred", 0 * ref, ref)
    for amp in (1.0, 1 / 32768, 1e-8):
        x = torch.zeros(N, dtype=torch.float64); x[20000] = amp
        report(f"click {amp:.1e}", x, ref)
        report(f"DC {amp:.1e}", torch.full((N,), amp, dtype=torch.float64) * 0.5, ref)
    half = ref + deg; half = half.clone(); half[N // 2:] = 0
    report("half digital silence", half, ref)
    report("half 1e-7", torch.cat((half[:N // 2], 1e-7 * ref[N // 2:])), ref)
    print(f"--- seed {seed}: quiet target")
    for db in (-60, -120, -200):
        report(f"target {db} dB, pred same+noise", (ref + deg) * 10 ** (db / 20), ref * 10 ** (db / 20))
        report(f"target {db} dB, pred loud", ref + deg, ref * 10 ** (db / 20))
