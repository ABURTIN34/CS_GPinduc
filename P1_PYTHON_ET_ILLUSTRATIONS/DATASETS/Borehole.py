import numpy as np
import math
import pandas as pd

"https://www.sfu.ca/~ssurjano/borehole.html"

def borehole(Rw, R, Tu, Hu, Tl, Hl, L,Kw):
    numerator = 2 * math.pi * Tu * (Hu - Hl)
    denominator = (math.log(R / Rw) * (1 + (2 * L * Tu) / (math.log(R / Rw) * Rw**2 * Kw) + Tu / Tl))
    Q = numerator / denominator
    return round(Q, 3)

def generate_data(n_samples=100):
    Rw = np.random.uniform(0.05, 0.15, n_samples)
    R = np.random.uniform(100, 50000, n_samples)
    Tu = np.random.uniform(63070, 115600, n_samples)
    Hu = np.random.uniform(990, 1110, n_samples)
    Tl = np.random.uniform(63.1, 116, n_samples)
    Hl = np.random.uniform(700, 820, n_samples)
    L = np.random.uniform(1120, 1680, n_samples)
    Kw = np.random.uniform(9855, 12045, n_samples)

    X = np.vstack((Rw, R, Tu, Hu, Tl, Hl, L,Kw)).T
    X = np.round(X, 3)  

    Y = np.array([borehole(Rw[i], R[i], Tu[i], Hu[i], Tl[i], Hl[i], L[i], Kw[i]) for i in range(n_samples)]).reshape(-1, 1)

    columns = ['Rw', 'R', 'Tu', 'Hu', 'Tl', 'Hl', 'L', 'Kw','Q']
    data = np.hstack((X, Y))
    df = pd.DataFrame(data, columns=columns)

    df.to_csv("./DATASETS/Borehole2.csv", index=False)

generate_data(n_samples=1000)
