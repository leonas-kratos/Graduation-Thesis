import csv
import math
import time
import numpy as np
from numba import njit
from eval_sfmcc_offline import parse_setup, dist_to_polyline
from mcc_events import event_update

_update = njit(cache=True)(event_update)

@njit(fastmath=True)
def run_replay(rows, anchors, init_xy, q_xy, q_v, q_theta, r_uwb, rv, rt, bw, low, high):
    n = 4
    x = np.zeros(n, dtype=np.float64)
    x[0] = init_xy[0]
    x[1] = init_xy[1]
    x[2] = 0.0
    x[3] = 0.0
    
    P = np.diag(np.array([500.0**2, 500.0**2, 200.0**2, (45.0 * math.pi / 180.0)**2], dtype=np.float64))
    Q = np.diag(np.array([q_xy, q_xy, q_v, q_theta], dtype=np.float64))
    
    alpha = 1e-3
    beta = 2.0
    kappa = 0.0
    mode = 2  # SF-MCCUKF
    adapt = 1.0
    limits = np.array([low, high], dtype=np.float64)
    
    N = len(rows)
    out_pts = np.empty((N, 2), dtype=np.float64)
    
    for i in range(N):
        ts = rows[i, 0]
        aid = int(rows[i, 1])
        r2d = rows[i, 2]
        v = rows[i, 3]
        theta_deg = rows[i, 4]
        
        dt = ts - rows[i-1, 0] if i > 0 else 0.05
        
        x, P, adapt = _update(
            x, P, Q, anchors, aid, r2d, dt, v,
            theta_deg * (math.pi / 180.0), mode, r_uwb, rv, rt,
            alpha, beta, kappa, bw, limits, adapt
        )
        out_pts[i, 0] = x[0]
        out_pts[i, 1] = x[1]
        
    return out_pts

def main():
    setup_file = "setup.txt"
    raw_csv = "raw_ranges_20261104_201700.csv"
    
    anchors_dict, trajs = parse_setup(setup_file)
    gt_polyline = trajs["realtime"]
    anchor_keys = sorted(anchors_dict.keys())
    anchors_arr = np.array([anchors_dict[k] for k in anchor_keys], dtype=np.float64)
    
    print(f"Loading data from {raw_csv}...")
    records = []
    H = 1200.0
    with open(raw_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            aid = row.get("anchor_id", "").strip().lower()
            r3d = float(row.get("range_raw_3d") or 0.0)
            if r3d > 0 and aid in anchors_dict:
                ts = float(row.get("timestamp") or 0.0)
                v = float(row.get("robot_v") or 0.0)
                deg = float(row.get("robot_deg") or 0.0)
                r2d = math.sqrt(max(10.0, r3d * r3d - H * H))
                records.append([ts, float(anchor_keys.index(aid)), r2d, v, -deg])
                
    rows = np.array(records, dtype=np.float64)
    print(f"Loaded {len(rows)} measurements.")
    
    init_xy = np.array([537.2, 443.5], dtype=np.float64)
    
    # Warmup JIT
    print("⚡ Compiling Numba JIT...")
    _ = run_replay(rows[:100], anchors_arr, init_xy, 150.0, 1000.0, 0.05, 800.0, 20.0, 0.3, 400.0, 0.5, 21.0)
    print("✅ JIT compilation finished!")
    
    # Grid Search space
    q_xy_vals    = [10.0, 50.0, 100.0, 150.0, 250.0, 400.0]
    r_uwb_vals   = [50.0, 100.0, 200.0, 400.0, 800.0]
    bw_vals      = [150.0, 250.0, 350.0, 450.0]
    rv_vals      = [5.0, 20.0, 50.0]
    rt_vals      = [0.1, 0.3, 1.0]
    
    total_iters = len(q_xy_vals) * len(r_uwb_vals) * len(bw_vals) * len(rv_vals) * len(rt_vals)
    print(f"🚀 Bat dau Grid Search {total_iters} cau hinh...")
    
    t0 = time.time()
    results = []
    
    count = 0
    for q_xy in q_xy_vals:
        for r_uwb in r_uwb_vals:
            for bw in bw_vals:
                for rv in rv_vals:
                    for rt in rt_vals:
                        pts = run_replay(
                            rows, anchors_arr, init_xy,
                            q_xy=q_xy, q_v=50.0, q_theta=0.01,
                            r_uwb=r_uwb, rv=rv, rt=rt,
                            bw=bw, low=0.5, high=21.0
                        )
                        errs = dist_to_polyline(pts, gt_polyline)
                        rmse = np.sqrt(np.mean(errs ** 2)) / 10.0  # cm
                        mae = np.mean(errs) / 10.0                 # cm
                        results.append((rmse, mae, q_xy, r_uwb, bw, rv, rt))
                        count += 1
                        if count % 100 == 0:
                            print(f"   Da xong {count}/{total_iters} ({(time.time()-t0):.1f}s)...")
                            
    t_total = time.time() - t0
    print(f"🎉 Hoan thanh {total_iters} cau hinh trong {t_total:.1f}s (toc do: {total_iters/t_total:.1f} iters/s)")
    
    results.sort(key=lambda x: x[0])
    
    print("\n" + "=" * 80)
    print("🏆 TOP 10 CAU HINH SF-MCCUKF TOT NHAT (RMSE THAP NHAT):")
    print("=" * 80)
    print(f"{'Rank':<10} | {'RMSE (cm)':<10} | {'MAE (cm)':<10} | {'Q_xy':<8} | {'R_uwb':<8} | {'bw':<8} | {'rv':<6} | {'rt':<6}")
    print("-" * 80)
    for i, res in enumerate(results[:10]):
        rmse, mae, q_xy, r_uwb, bw, rv, rt = res
        print(f"Top {i+1:<6} | {rmse:10.2f} | {mae:10.2f} | {q_xy:<8.1f} | {r_uwb:<8.1f} | {bw:<8.1f} | {rv:<6.1f} | {rt:<6.2f}")
    print("=" * 80)

if __name__ == "__main__":
    main()
