"""Constant chain of the paper (v1 onward): C_a = 1/pi^2, C_b = sqrt(6/5)/pi, with the certified
interpolation bounds C_I <= 33/8 and C_L <= 2/15 established in exact arithmetic by cert_check.py.
Prints the values of the constants table (Appendix A) and the radius at which the second term of Theorem B first falls
below ||u_h||_a (Remark 5.4).  Standard library only.  (cert_check.py prints the older chain with
C_a = 2/pi^2, C_b = sqrt(12/5)/pi; its certificates are unaffected.)"""
import math

Ca = 1 / math.pi**2
Cb = math.sqrt(6 / 5) / math.pi
Ct = 1 + 2 * math.sqrt(2) * Cb + math.sqrt(10) * Ca          # C_theta, Lemma 4.1
Ce = 1 + 4 * Ct                                               # C_eta, (5.1)
CI, CL = 33 / 8, 2 / 15
print(f'C_a={Ca:.5f} C_b={Cb:.5f} C_theta={Ct:.5f} C_eta={Ce:.4f}')
for dinv in (8, 12):
    d = 1 / dinv
    CB = d**-6 * (47.18 + 3456 * d**-2)                      # Lemma 4.4
    CP = 1 + 9 * Ct * CI + 9 * math.sqrt(CB) * (Ca + CL * Ct / 4)   # Theorem A, r >= 2
    Cd = CI * Ce * (1 + 5 * CP)                               # Lemma 5.1
    th = Cd / (1 + Cd)

    def f(l):
        m = max(0, (l - 4) // 8)
        return math.log(CP) + 2 * math.log(Cd) + math.log(2 * l + 9) + m / 2 * math.log(th)
    lo, hi = 1, 10**14
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if f(mid) < 0 else (mid + 1, hi)
    print(f'delta=1/{dinv}: C_B={CB:.3e} CPbar={CP:.3e} C_d={Cd:.3e} 1-theta={1 - th:.2e} '
          f'Theorem B informative from l={lo:.2e}')
print(f'glued part 1+9*C_theta*33/8 = {1 + 9 * Ct * CI:.1f}; 9*C_theta = {9 * Ct:.2f}')
