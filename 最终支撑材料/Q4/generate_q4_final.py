# -*- coding: utf-8 -*-
"""Q4 final output generation — all deliverables from frozen production solution."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
Q4_ROOT = Path(r'd:\虚拟C盘\CUMCM2026Problems\A题\Q4')
WORKSPACE = Path(r'd:\虚拟C盘\CUMCM2026Problems\A题')
ATTACHMENT1 = WORKSPACE / '附件' / '附件1.xlsx'
ATTACHMENT2 = WORKSPACE / '附件' / '附件2.xlsx'

sys.path.insert(0, str(Q4_ROOT))
import q4_study
from material_properties import APPENDIX3, APPENDIX4
from radius import RadiusData

HOUR = 3600.0
R0 = 0.020  # m
TARGET_RADII_M = np.round(np.arange(0.0, 0.020 + 1e-12, 0.001), 12)
TARGET_RADII_CM = TARGET_RADII_M * 100.0  # [0.0, 0.1, ..., 2.0]
N_SPATIAL = len(TARGET_RADII_CM)  # 21

# ---------------------------------------------------------------------------
# Load four cases
# ---------------------------------------------------------------------------
CASES = {'A': ('const', 'appendix3'), 'B': ('linear', 'appendix3'),
         'C': ('const', 'appendix4'), 'D': ('linear', 'appendix4')}
runs = {}
for case, (rad, props) in CASES.items():
    label = q4_study.make_label(f'case{case}', 1600, 10, rad, props, 'base', True)
    runs[case] = q4_study.load_cache(label)
    print(f"Loaded case {case}: td={runs[case]['meta']['td_hours']:.6f}h")

run_d, run_a, run_b, run_c = runs['D'], runs['A'], runs['B'], runs['C']
td_d_s = run_d['meta']['td_seconds']
td_d_h = run_d['meta']['td_hours']
td_a_h, td_b_h, td_c_h = run_a['meta']['td_hours'], run_b['meta']['td_hours'], run_c['meta']['td_hours']

# Shapley values (from existing CSV)
with open(Q4_ROOT / 'q4_shapley_attribution.csv', encoding='utf-8-sig') as f:
    shr = list(csv.DictReader(f))[0]
phi_R_h = float(shr['phi_R_h'])
phi_P_h = float(shr['phi_P_h'])

# Balance validation
with open(Q4_ROOT / 'q4_balance_validation.json', encoding='utf-8') as f:
    bal = json.load(f)
bal_prod = bal['production_run']

# Radius consistency
with open(Q4_ROOT / 'q4_radius_consistency.json', encoding='utf-8') as f:
    cons = json.load(f)
cons_end = cons['drying_end_comparison']

# Field convergence
with open(Q4_ROOT / 'q4_field_convergence.json', encoding='utf-8') as f:
    fc = json.load(f)

# Transition check
with open(Q4_ROOT / 'q4_transition_check.json', encoding='utf-8') as f:
    tr = json.load(f)

# Sensitivity
with open(Q4_ROOT / 'q4_radius_sensitivity.json', encoding='utf-8') as f:
    rsens = json.load(f)
with open(Q4_ROOT / 'q4_environment_check.json', encoding='utf-8') as f:
    esens = json.load(f)

print(f"\nFormal: td={td_d_h:.6f}h, bracket=[{run_d['meta']['bracket'][0]:.6f},{run_d['meta']['bracket'][1]:.6f}]")
print(f"R(td)={run_d['meta']['R_at_td_m']*100:.4f}cm, critical={run_d['meta']['critical_location_m']}m")


# =========================================================================
# PART 1 — result4.xlsx
# =========================================================================
def generate_result4():
    print("\n--- Generating result4.xlsx ---")

    times = run_d['times']       # (3067,)
    mapped_C = run_d['mapped_C'] # (3067, 21)
    valid = run_d['valid']
    output_R = run_d['output_R'] # current radius in m at each time
    surface_C = run_d['surface_C']

    # Build time->row index mapping
    t2i = {}
    for i, t in enumerate(times):
        t2i[round(float(t), 6)] = i

    td_int = int(td_d_s)
    last_60 = (td_int // 60) * 60  # 183900
    print(f"Last time row: {last_60}s = {last_60/HOUR:.6f}h")

    # Create workbook
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Sheet1'

    # Header row
    headers = ['时间\\到药材中心的距离'] + [float(r) for r in TARGET_RADII_CM] + ['药材表面']
    for col, val in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col)
        cell.value = val
        cell.font = Font(name='宋体', size=10)
        if col == 1:
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        elif col == len(headers):
            cell.alignment = Alignment(horizontal='center', vertical='center')
        else:
            cell.alignment = Alignment(horizontal='center', vertical='center')

    # Data rows: t = 60, 120, ..., 183900
    thin = Border(left=Side('thin'), right=Side('thin'), top=Side('thin'), bottom=Side('thin'))
    n_rows = 0
    t_write = 60
    while t_write <= last_60:
        key = round(float(t_write), 6)
        if key in t2i:
            i = t2i[key]
            R_t = output_R[i]
            C_t = mapped_C[i]
            V_t = valid[i]

            # Time column
            c_time = ws.cell(row=n_rows + 2, column=1)
            c_time.value = t_write
            c_time.number_format = '0'
            c_time.border = thin

            # Spatial columns (0.0 to 2.0 cm)
            for col_idx in range(N_SPATIAL):
                r_m = float(TARGET_RADII_M[col_idx])
                cell = ws.cell(row=n_rows + 2, column=col_idx + 2)
                if r_m <= R_t * (1.0 + 1e-15) and bool(V_t[col_idx]):
                    cell.value = round(float(C_t[col_idx]), 4)
                    cell.number_format = '0.0000'
                else:
                    cell.value = None  # genuinely blank
                cell.border = thin

            # Surface column: always use surface_C (xi=1), independent of physical 2.0cm position
            surf_cell = ws.cell(row=n_rows + 2, column=N_SPATIAL + 2)
            surf_val = run_d['surface_C'][i]
            if not np.isnan(surf_val):
                surf_cell.value = round(float(surf_val), 4)
                surf_cell.number_format = '0.0000'
            else:
                surf_cell.value = None
            surf_cell.border = thin

            n_rows += 1
        t_write += 60

    print(f"Written {n_rows} data rows (t=60 to t={last_60})")

    # Column widths
    ws.column_dimensions['A'].width = 14
    for c in range(2, N_SPATIAL + 3):
        ws.column_dimensions[openpyxl.utils.get_column_letter(c)].width = 9

    out_path = Q4_ROOT / 'result4.xlsx'
    wb.save(out_path)
    print(f"Saved: {out_path}")
    return out_path


# =========================================================================
# PART 2 — paper_table6.csv + .tex
# =========================================================================
def generate_paper_table6():
    print("\n--- Generating paper_table6.csv ---")

    paper_times_h = [6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0]
    locs_cm = [0.0, 0.5, 1.0]
    locs_m = [c / 100.0 for c in locs_cm]
    surface_idx = N_SPATIAL - 1  # last column index (2.0 cm)

    # Build lookup
    t2i = {}
    for i, t in enumerate(run_d['times']):
        t2i[round(float(t), 6)] = i

    rows = []
    for t_h in paper_times_h:
        t_s = t_h * HOUR
        key = round(t_s, 6)
        i = t2i[key]
        R_t = run_d['output_R'][i]
        C_t = run_d['mapped_C'][i]
        V_t = run_d['valid'][i]

        def get_c(r_m):
            col_idx = int(round(r_m / 0.001))
            if col_idx >= N_SPATIAL:
                return None
            if r_m <= R_t * (1.0 + 1e-15) and bool(V_t[col_idx]):
                return round(float(C_t[col_idx]), 4)
            return None

        rows.append({
            'time_h': round(t_h, 6),
            'R_cm': round(R_t * 100, 4),
            'C_0': get_c(0.0),
            'C_0.5': get_c(0.005),   # 0.5 cm = 0.005 m
            'C_1.0': get_c(0.01),    # 1.0 cm = 0.01 m
            'C_surf': round(float(run_d['surface_C'][i]), 4),  # surface = xi=1 from dedicated array
        })

    # Drying end row
    key_end = round(td_d_s, 6)
    i_end = t2i[key_end]
    R_end = run_d['output_R'][i_end]
    C_end = run_d['mapped_C'][i_end]
    V_end = run_d['valid'][i_end]

    def get_c_end(r_m):
        col_idx = int(round(r_m / 0.001))
        if col_idx >= N_SPATIAL:
            return None
        if r_m <= R_end * (1.0 + 1e-15) and bool(V_end[col_idx]):
            return round(float(C_end[col_idx]), 4)
        return None

    rows.append({
        'time_h': round(td_d_h, 6),
        'R_cm': round(R_end * 100, 4),
        'C_0': get_c_end(0.0),
        'C_0.5': get_c_end(0.005),   # 0.5 cm = 0.005 m
        'C_1.0': get_c_end(0.01),    # 1.0 cm = 0.01 m
        'C_surf': round(float(run_d['surface_C'][i_end]), 4),  # surface = xi=1 from dedicated array
    })

    # Save CSV
    csv_path = Q4_ROOT / 'paper_table6.csv'
    fields = ['time_h', 'R_cm', 'C_0', 'C_0.5', 'C_1.0', 'C_surf']
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {csv_path}")

    # Save LaTeX
    tex_path = Q4_ROOT / 'paper_table6.tex'
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write('\\begin{table}[htbp]\n')
        f.write('\\centering\n')
        f.write('\\caption{Case D 典型时刻的水分分布（生产解）}\n')
        f.write('\\label{tab:table6}\n')
        f.write('\\begin{tabular}{cccccc}\n')
        f.write('\\hline\n')
        f.write('时间 / h & $R(t)$/cm & $C$(0 cm) & $C$(0.5 cm) & $C$(1.0 cm) & $C$(表面) \\\\\n')
        f.write('\\hline\n')
        for row in rows:
            def fmt(v):
                return '--' if v is None else f'{v:.4f}'
            label = '烘干结束' if abs(row['time_h'] - td_d_h) < 0.001 else f'{row["time_h"]:.1f}'
            line = f'{label} & {fmt(row["R_cm"])} & {fmt(row["C_0"])} & '
            line += f'{fmt(row["C_0.5"])} & {fmt(row["C_1.0"])} & {fmt(row["C_surf"])} \\\\'
            f.write(line + '\n')
        f.write('\\hline\n')
        f.write('\\end{tabular}\n')
        f.write('\\end{table}\n')
    print(f"Saved: {tex_path}")
    return csv_path, tex_path


# =========================================================================
# PART 3 — Convergence table
# =========================================================================
def generate_convergence_table():
    print("\n--- Generating q4_convergence_table.csv ---")

    spatial_rows = []
    with open(Q4_ROOT / 'q4_spatial_convergence.csv', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            spatial_rows.append(row)

    temporal_rows = []
    with open(Q4_ROOT / 'q4_temporal_convergence.csv', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            temporal_rows.append(row)

    out_rows = []
    for row in spatial_rows:
        n = int(row['N'])
        td_h = float(row['td_hours'])
        e_td = row['E_td_vs_next_finer_h'].strip()
        ratio = row['successive_ratio']
        note = 'production' if n == 1600 else ('reference' if n == 3200 else '')
        out_rows.append({'N': n, 'late_dt_s': row['late_dt_s'], 'td_h': f'{td_h:.6f}',
                         'E_td_vs_finest_h': e_td, 'observed_order': ratio if ratio else '',
                         'note': note})

    for row in temporal_rows:
        dt = float(row['late_dt_s'])
        td_h = float(row['td_hours'])
        delta = row['abs_delta_td_vs_finest_h']
        note = 'production' if dt == 10.0 else ''
        out_rows.append({'N': '1600', 'late_dt_s': dt, 'td_h': f'{td_h:.6f}',
                         'E_td_vs_finest_h': delta, 'observed_order': '', 'note': note})

    csv_path = Q4_ROOT / 'q4_convergence_table.csv'
    fields = ['N', 'late_dt_s', 'td_h', 'E_td_vs_finest_h', 'observed_order', 'note']
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Saved: {csv_path}")
    return csv_path


# =========================================================================
# PART 4 — Factorial/Shapley table
# =========================================================================
def generate_attribution_table():
    print("\n--- Generating q4_factorial_shapley_table.csv ---")

    tA_h, tB_h, tC_h, tD_h = td_a_h, td_b_h, td_c_h, td_d_h
    s = shr  # from shapley CSV

    out_rows = [
        ('A', 'fixed R=2 cm + Appendix 3', f'{tA_h:.6f}'),
        ('B', 'moving R(t) + Appendix 3', f'{tB_h:.6f}'),
        ('C', 'fixed R=2 cm + Appendix 4', f'{tC_h:.6f}'),
        ('D', 'moving R(t) + Appendix 4', f'{tD_h:.6f}'),
        ('', '--- Conditional effects ---', ''),
        ('B-A', 'shrinkage | Appendix 3', f'{(tB_h-tA_h):+.6f}'),
        ('C-A', 'property | fixed R', f'{(tC_h-tA_h):+.6f}'),
        ('D-C', 'shrinkage | Appendix 4', f'{(tD_h-tC_h):+.6f}'),
        ('D-B', 'property | moving R', f'{(tD_h-tB_h):+.6f}'),
        ('D-A', 'total effect', f'{(tD_h-tA_h):+.6f}'),
        ('', '--- Interaction ---', ''),
        ('interaction', 't_D - t_B - t_C + t_A', f'{(tD_h-tB_h-tC_h+tA_h):+.6f}'),
        ('', '--- Shapley attribution ---', ''),
        ('phi_R', 'geometry (order-symmetric)', f'{phi_R_h:+.6f}'),
        ('phi_P', 'property (order-symmetric)', f'{phi_P_h:+.6f}'),
        ('closure', 'phi_R + phi_P = D-A', f'{(phi_R_h+phi_P_h):+.6f}'),
    ]

    csv_path = Q4_ROOT / 'q4_factorial_shapley_table.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['case', 'desc', 'td_h'])
        writer.writerows(out_rows)
    print(f"Saved: {csv_path}")
    return csv_path


# =========================================================================
# PART 5 — Figures
# =========================================================================
def generate_figures():
    print("\n--- Generating figures ---")
    plt.rcParams.update({
        'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
        'figure.dpi': 150, 'savefig.dpi': 150,
        'axes.spines.top': False, 'axes.spines.right': False,
        'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
    })

    # Load radius trajectory from attachment 2
    radius_data = RadiusData.from_excel(ATTACHMENT2, interpolation='linear')
    R_obs_full = radius_data.radius_at(radius_data.time)  # full measured R(t)
    t_full_h = radius_data.time / HOUR

    # Get Case D trajectory (use output arrays: 3067 rows at 60s intervals)
    output_R = run_d['output_R']
    times = run_d['times']
    td_h = td_d_h

    # Compute R_ideal and S_cons along trajectory
    xi_fine = np.linspace(0, 1, 1000)
    dxi = xi_fine[1] - xi_fine[0]
    g_C0 = (760.0 + 90.0 * 2.55) / (1.0 + 2.55)  # g(C0) at C=2.55

    # Sample at many points for smooth curves
    n_pts = 600
    t_plot_h = np.linspace(0, td_h, n_pts)
    R_obs_plot, R_ideal_plot, S_cons_plot = [], [], []

    for t_h in t_plot_h:
        t_s = t_h * HOUR
        # Find nearest timestep in output (times array)
        idx = int(np.argmin(np.abs(times - t_s)))
        if idx >= len(times): idx = len(times) - 1
        C_t = run_d['mapped_C'][idx]
        R_obs_t = output_R[idx]

        C_fine = np.interp(xi_fine, np.linspace(0, 1, len(C_t)), C_t)
        rho_C = 760.0 + 90.0 * C_fine
        g_C = rho_C / (1.0 + C_fine)
        integral_val = 2.0 * np.sum(g_C * xi_fine * dxi)
        R_ideal_t = R0 * np.sqrt(g_C0 / integral_val)
        S_cons_t = (R_obs_t / R_ideal_t) ** 2
        R_obs_plot.append(R_obs_t * 100)
        R_ideal_plot.append(R_ideal_t * 100)
        S_cons_plot.append(S_cons_t)

    # Figure 1: Radius consistency
    fig1, axes1 = plt.subplots(2, 1, figsize=(7, 7), gridspec_kw={'height_ratios': [3, 1]})

    ax1 = axes1[0]
    ax1.plot(t_plot_h, R_obs_plot, 'b-', linewidth=1.5, label=r'$R_\mathrm{obs}(t)$ (附件2)')
    ax1.plot(t_plot_h, R_ideal_plot, 'r--', linewidth=1.5, label=r'$R_\mathrm{ideal}(t)$ (干质量守恒)')
    ax1.axvline(x=td_h, color='gray', linestyle=':', alpha=0.7, label=f'烘干结束 ($t_d={td_h:.2f}$ h)')
    ax1.set_xlabel('时间 / h')
    ax1.set_ylabel('半径 / cm')
    ax1.set_title('实测半径与理想半径对比')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, td_h * 1.05)

    ax2 = axes1[1]
    ax2.plot(t_plot_h, S_cons_plot, 'g-', linewidth=1.5)
    ax2.axhline(y=1.0, color='k', linestyle=':', alpha=0.5)
    ax2.axvline(x=td_h, color='gray', linestyle=':', alpha=0.7)
    ax2.set_xlabel('时间 / h')
    ax2.set_ylabel(r'$S_\mathrm{cons}(t) = [R_\mathrm{obs}(t)/R_\mathrm{ideal}(t)]^2$')
    ax2.set_title('半径一致性指标')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, td_h * 1.05)
    min_idx = np.argmin(S_cons_plot)
    ax2.annotate(f'Min: {S_cons_plot[min_idx]:.6f}',
                xy=(t_plot_h[min_idx], S_cons_plot[min_idx]),
                xytext=(t_plot_h[min_idx]+3, S_cons_plot[min_idx]+0.03),
                arrowprops=dict(arrowstyle='->', color='gray'), fontsize=9)

    fig1.tight_layout()
    fig1_path = Q4_ROOT / 'q4_radius_consistency_figure.png'
    fig1.savefig(fig1_path)
    print(f"Saved: {fig1_path}")
    plt.close(fig1)

    # Figure 2: Dynamic mechanism
    fig2, ax = plt.subplots(figsize=(7, 5))
    clock_step = max(1, len(run_d['times']) // 1500)
    clock_ts = run_d['times'][::clock_step]

    clock_t_h, clock_G, clock_Q, clock_Lam = [], [], [], []
    for t_s in clock_ts:
        if t_s > td_d_s: break
        idx = int(np.argmin(np.abs(run_d['times'] - t_s)))
        R_t = run_d['output_R'][idx]
        C_c = run_d['mapped_C'][idx][0]
        T_c = run_d['mapped_T'][idx][0]
        g_r = (R0 / R_t) ** 2
        D4_c = APPENDIX4.diffusivity(np.array([C_c]), np.array([T_c]))[0]
        D3_c = APPENDIX3.diffusivity(np.array([C_c]), np.array([T_c]))[0]
        Q_D = D4_c / D3_c
        clock_t_h.append(t_s / HOUR)
        clock_G.append(g_r)
        clock_Q.append(Q_D)
        clock_Lam.append(g_r * Q_D)

    clock_t_h = np.array(clock_t_h)
    ax.plot(clock_t_h, clock_G, 'b-', linewidth=1.5, label=r'$G_R(t)=(R_0/R(t))^2$')
    ax.plot(clock_t_h, clock_Q, 'g-', linewidth=1.5, label=r'$Q_D=D_4/D_3$ (中心)')
    ax.plot(clock_t_h, clock_Lam, 'r-', linewidth=1.5, label=r'$\Lambda_c=G_R\cdot Q_D$')
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label=r'$\Lambda=1$')

    # Mark Lambda=1 crossing
    lam_arr = np.array(clock_Lam)
    for i in range(1, len(lam_arr)):
        if lam_arr[i-1] < 1.0 and lam_arr[i] >= 1.0:
            t_cross = clock_t_h[i-1] + (1.0 - lam_arr[i-1]) / (lam_arr[i] - lam_arr[i-1]) * (clock_t_h[i] - clock_t_h[i-1])
            ax.axvline(x=t_cross, color='orange', linestyle=':', alpha=0.8,
                      label=f'$\\Lambda_c=1$ 穿越 ({t_cross:.2f} h)')
            break

    ax.set_xlabel('时间 / h')
    ax.set_ylabel('无量纲值')
    ax.set_title('动态输运机制诊断量')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, td_h * 1.05)
    fig2.tight_layout()
    fig2_path = Q4_ROOT / 'q4_dynamic_mechanism_figure.png'
    fig2.savefig(fig2_path)
    print(f"Saved: {fig2_path}")
    plt.close(fig2)

    # Figure 3: Center moisture crossover
    fig3, ax = plt.subplots(figsize=(7, 5))
    step = max(1, len(run_d['times']) // 1500)
    idx_d = [i for i in range(0, len(run_d['times']), step) if run_d['times'][i] <= td_d_s]
    t_d_samp = np.array([run_d['times'][i] / HOUR for i in idx_d])
    C_D_c = np.array([run_d['mapped_C'][i][0] for i in idx_d])

    # Case A at same times
    t2i_a = {round(float(t), 6): i for i, t in enumerate(run_a['times'])}
    C_A_c = []
    for t_s in run_d['times'][::step]:
        if t_s > td_d_s: break
        key = round(t_s, 6)
        if key in t2i_a:
            C_A_c.append(run_a['mapped_C'][t2i_a[key]][0])
        else:
            C_A_c.append(np.nan)
    C_A_c = np.array(C_A_c)

    ax.plot(t_d_samp, C_D_c, 'r-', linewidth=1.5, label='Case D (收缩+附4)')
    ax.plot(t_d_samp, C_A_c, 'b-', linewidth=1.5, label='Case A (固定半径+附3)')

    # Find crossover
    diff = C_D_c - C_A_c
    for i in range(1, len(diff)):
        if np.isfinite(diff[i-1]) and np.isfinite(diff[i]) and diff[i-1] * diff[i] < 0:
            t_xo = t_d_samp[i-1] - diff[i-1] * (t_d_samp[i] - t_d_samp[i-1]) / (diff[i] - diff[i-1])
            ax.axvline(x=t_xo, color='green', linestyle=':', alpha=0.8,
                      label=f'中心水分交叉 ({t_xo:.2f} h)')
            break

    ax.axhline(y=0.15, color='gray', linestyle='--', alpha=0.5, label='临界含水率 0.15')
    ax.axvline(x=td_h, color='k', linestyle=':', alpha=0.5, label=f'烘干结束 ({td_h:.2f} h)')
    ax.set_xlabel('时间 / h')
    ax.set_ylabel('中心水分含量 $X$')
    ax.set_title('Case A/D 中心水分对比')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3_path = Q4_ROOT / 'q4_center_crossover_figure.png'
    fig3.savefig(fig3_path)
    print(f"Saved: {fig3_path}")
    plt.close(fig3)

    # Figure 4: Shapley waterfall
    fig4, ax = plt.subplots(figsize=(7, 4))
    labels = ['Case A\n(基准)', '物性贡献\n$\\varphi_P$', '几何贡献\n$\\varphi_R$', 'Case D\n(最终)']
    values = [td_a_h, phi_P_h, phi_R_h, td_d_h]
    colors = ['steelblue', 'coral', 'forestgreen', 'steelblue']
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.8)
    ax.axhline(y=td_a_h, color='gray', linestyle='--', alpha=0.7, label=f'基准 = {td_a_h:.4f} h')
    for bar, val in zip(bars, values):
        h = bar.get_height()
        ax.annotate(f'{val:.4f} h', xy=(bar.get_x()+bar.get_width()/2, h),
                   xytext=(0, 3 if val >= 0 else -14), textcoords="offset points",
                   ha='center', va='bottom' if val >= 0 else 'top', fontsize=9)
    ax.set_ylabel('烘干时间 / h')
    ax.set_title('Shapley 对称归因瀑布图')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    fig4.tight_layout()
    fig4_path = Q4_ROOT / 'q4_shapley_waterfall.png'
    fig4.savefig(fig4_path)
    print(f"Saved: {fig4_path}")
    plt.close(fig4)

    return fig1_path, fig2_path, fig3_path, fig4_path


# =========================================================================
# MAIN
# =========================================================================
def main():
    print("=" * 70)
    print("Q4 Final Output Generation")
    print("=" * 70)

    r4 = generate_result4()
    t6_csv, t6_tex = generate_paper_table6()
    conv = generate_convergence_table()
    attr = generate_attribution_table()
    figs = generate_figures()

    print("\n" + "=" * 70)
    print("Intermediate outputs complete.")
    print("=" * 70)
    for p in [r4, t6_csv, t6_tex, conv, attr] + list(figs):
        print(f"  {p}")


if __name__ == "__main__":
    main()
