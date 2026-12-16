import numpy as np
import matplotlib.pyplot as plt

n = 15
N = 100 * n
p = (2 * n + 1) / 3
T_list = [4, 8, 16, 32, 64, 128]
K = 40
dt = 0.002


def f(t):
    return np.sign(t) * np.abs(t) ** p


M = int(round(N / dt))
if M % 2:
    M += 1
t = np.linspace(0, N, M + 1)
h = t[1] - t[0]
ft = f(t)
f_even = 0.5 * (ft + f(-t))
f_odd = 0.5 * (ft - f(-t))

w_simpson = np.ones(M + 1)
w_simpson[1:-1:2] = 4
w_simpson[2:-1:2] = 2
w_simpson *= h / 3


def simpson(y):
    return np.dot(w_simpson, y)


def fourier_term(k, T):
    w = 2 * np.pi * k / T
    re = 2 * simpson(f_even * np.cos(w * t))
    im = -2 * simpson(f_odd * np.sin(w * t))
    return re, im


def amplitude(re, im):
    return np.sqrt(re ** 2 + im ** 2)


ks = np.arange(0, K + 1)
results = {}

for T in T_list:
    re_arr = np.zeros(len(ks))
    im_arr = np.zeros(len(ks))
    for i, k in enumerate(ks):
        re_arr[i], im_arr[i] = fourier_term(k, T)
    results[T] = (2 * np.pi * ks / T, re_arr, im_arr, amplitude(re_arr, im_arr))
    print(f"T = {T:3d}: готово")

for T in T_list:
    w, re, im, amp = results[T]
    print(f"\n=== T = {T} ===")
    print(f"{'k':>3} | {'w_k':>10} | {'Re F(w_k)':>14} | {'Im F(w_k)':>14} | {'|F(w_k)|':>14}")
    print("-" * 66)
    for k in range(len(ks)):
        print(f"{k:>3} | {w[k]:>10.5f} | {re[k]:>14.5e} | {im[k]:>14.5e} | {amp[k]:>14.5e}")

fig1, axes1 = plt.subplots(2, 3, figsize=(15, 8))
for ax, T in zip(axes1.ravel(), T_list):
    w, re, im, amp = results[T]
    ax.stem(w, re, basefmt=" ")
    ax.set_title(f"Re F(w_k),  T = {T}")
    ax.set_xlabel("w_k")
    ax.set_ylabel("Re F(w_k)")
    ax.grid(True)
fig1.suptitle(f"Дійсна частина інтеграла Фур'є, f(t)=t^({2*n+1}/3), N={N}")
fig1.tight_layout()

fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))
for ax, T in zip(axes2.ravel(), T_list):
    w, re, im, amp = results[T]
    ax.stem(w, amp, basefmt=" ")
    ax.set_title(f"|F(w_k)|,  T = {T}")
    ax.set_xlabel("w_k")
    ax.set_ylabel("|F(w_k)|")
    ax.grid(True)
fig2.suptitle(f"Спектр амплітуд, f(t)=t^({2*n+1}/3), N={N}")
fig2.tight_layout()

plt.show()