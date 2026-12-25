"""Run every sample end to end: analysis, suggestions, all attacks."""
import sys, time
from cipherlab import analysis, lang as L, samples, solvers

for s in samples.SAMPLES:
    if len(sys.argv) > 1 and s.id not in sys.argv[1:]:
        continue
    r = analysis.analyze(s.text)
    print(f"\n== {s.id} n={len(r.arr)} ic={r.ic:.4f} period={r.period}  " + ", ".join(f"{x.solver}:{x.weight:.2f}" for x in r.suggestions))
    t, times = time.perf_counter(), {}
    res = solvers.run(r, solvers.jobs_for([x.solver for x in r.suggestions]), {"alphabet": s.alphabet},
                      on_done=lambda j, d, e: times.__setitem__(j, d) or (e and print("ERR", j, repr(e))))
    ok = s.answer and res and L.to_text(L.letters(res[0].text)).startswith(s.answer)
    print(f"   {time.perf_counter()-t:.1f}s  correct={ok}  slowest={sorted(((round(v,1),k) for k,v in times.items()))[-2:]}")
    for c in res[:4]:
        print(f"   {c.confidence:.2f} fit={c.fit:.2f} {c.lang} {c.cipher} [{c.key[:24]}] {c.pretty[:60]!r}")
