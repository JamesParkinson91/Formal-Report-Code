import sys
import numpy as np
import pandas as pd

mu0 = 4e-7 * np.pi

# ENTER CONSTANTS AND ERRORS

n_p, L_p, R_p = 400, 0.043, 2.035
n_s = 500
A_sample = 2.62e-6
R_i, C = 9860, 481.8e-9

frac_err = {"R_i*C": 0.001035, "A_sample": 0.03836, "n_p/(L_p*R_p)": 0.002754}

x_col, y_col = "V_x /V", "V_y /V"
invert_y = False

H_per_Vx = n_p / (L_p * R_p)
B_per_Vy = R_i * C / (n_s * A_sample)
kappa = H_per_Vx * B_per_Vy


def shoelace(x, y):
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def split_cycles(x, frac=0.1):
    # find start of each cycle from rising crossings of the mean
    xc = x - x.mean()
    hi = frac * (xc.max() - xc.min()) / 2
    state = xc[0] > 0
    starts = []
    for i, v in enumerate(xc):
        if state and v < -hi:
            state = False
        elif (not state) and v > hi:
            state = True
            starts.append(i)
    return list(zip(starts[:-1], starts[1:]))


def cycle_area(x, y):
    # remove drift so the loop closes
    ramp = np.linspace(0, y[-1] - y[0], len(y))
    return shoelace(x, y - ramp)


def analyse(path):
    df = pd.read_csv(path)
    x = df[x_col].to_numpy(float)
    y = df[y_col].to_numpy(float)
    if invert_y:
        y = -y

    cycles = split_cycles(x)
    if len(cycles) == 0:
        cycles = [(0, len(x) - 1)]
    areas = np.array([cycle_area(x[a:b], y[a:b]) for a, b in cycles])
    area = areas.mean()
    if len(areas) > 1:
        area_sem = areas.std(ddof=1) / np.sqrt(len(areas))
    else:
        area_sem = np.nan

    # errors
    rel_stat = area_sem / area if np.isfinite(area_sem) else 0.0
    rel_sys = np.sqrt(sum(e ** 2 for e in frac_err.values()))
    area_phys = kappa * area
    area_phys_err = area_phys * np.hypot(rel_stat, rel_sys)


    print(path)
    print(f"  loop area : {area:.4g} +/- {area_sem:.2g} V^2 (stat)")
    print(f"  loop area : {area_phys:.4g} +/- {area_phys_err:.2g} J/m^3")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["transformer_iron_1.csv"]:        #change name to your csv name
        analyse(p)
