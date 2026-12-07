"""Implied robot tag size per robot and per tag id: lab print size / median(IPPE range / six-camera stereo range),
over every parabola with a refined rig and poses3d.csv. The anchors (182 mm) pin the lens and stereo scale to 1-5 %,
so this is a size check that needs no calipers. Usage: python experiments/tag_size_check.py"""
import sys, json, csv, glob
import numpy as np, cv2
sys.path.insert(0, "/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
from reconstruction.calibrate_from_tags import tag_object_points
R = "/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction"
tb = {p["parabola"]: p for p in json.load(open(f"{R}/rigs/vej02_parabolas.json"))["parabolas"]}
sync_all = json.load(open(f"{R}/output/flight_sync/sync.json"))["halves"]
fleet = json.load(open(f"{R}/rigs/zerog_fleet.json"))["robots"]
tag2robot = {}
for r in fleet:
    for t in r["side_tags_16h5"]: tag2robot[f"tag16h5:{t}"] = f"{r['name']} ({r['id']})"
    tag2robot[f"tag25h9:{r['bottom_tag_25h9']}"] = f"{r['name']} ({r['id']})"
LAB = {"tag16h5": 38.4, "tag25h9": 59.2}
objp = {"tag16h5": np.float64(tag_object_points("tag16h5", 38.4, 0, 0, False) / 1000),
        "tag25h9": np.float64(tag_object_points("tag25h9", 0, 59.2, 0, False) / 1000)}
rows = []
for p in sorted(tb):
    rigf = f"{R}/rigs/p{p:02d}_rig_solution_refined.json"
    posef = f"{R}/output/p{p:02d}_multicam/poses3d.csv"
    if not (glob.glob(rigf) and glob.glob(posef)): continue
    rig = json.load(open(rigf)); half = tb[p]["half"]
    f = rig["lens"]["f"]; K = np.array([[f, 0, 1920], [0, f, 1080], [0, 0, 1.0]]); D = np.array([rig["lens"]["k1"], rig["lens"]["k2"], 0, 0, 0.0])
    cams = {c: (np.array(e["R"]), np.array(e["t"])) for c, e in rig["halves"][half]["cameras"].items()}
    sync = sync_all[half]["offsets_s"]
    truth = {}
    for r in csv.DictReader(open(posef)):
        if r["tier"] in ("stereo_rod", "stereo_mixed"):
            truth.setdefault(r["robot"], []).append((float(r["t_ref_s"]), float(r["x_m"]), float(r["y_m"]), float(r["z_m"])))
    truth = {k: np.array(sorted(v)) for k, v in truth.items()}
    for cam, (Rc, tc) in cams.items():
        C = -Rc.T @ tc
        for fn in glob.glob(f"{R}/output/p{p:02d}_multicam/det/p{p:02d}_{cam}/*/detections.csv"):
            for r in csv.DictReader(open(fn)):
                key = f"{r['family']}:{r['tag_id']}"; rob = tag2robot.get(key)
                if rob is None or rob not in truth or int(r["hamming"]) != 0 or float(r["side_px"]) < 18: continue
                t_ref = float(r["time_s"]) + sync[cam]["offset"]
                T = truth[rob]; i = np.searchsorted(T[:, 0], t_ref)
                cand = [j for j in (i - 1, i) if 0 <= j < len(T) and abs(T[j, 0] - t_ref) <= 0.02]
                if not cand: continue
                pw = T[cand[0], 1:4] - C
                n, rvs, tvs, errs = cv2.solvePnPGeneric(objp[r["family"]], np.float64(json.loads(r["corners"])).reshape(-1, 1, 2), K, D, flags=cv2.SOLVEPNP_IPPE)
                if n == 0: continue
                t = tvs[int(np.argmin(np.ravel(errs)))].ravel()
                td = Rc @ pw; bear = np.degrees(np.arccos(np.clip(np.dot(t / np.linalg.norm(t), td / np.linalg.norm(td)), -1, 1)))
                if bear > 5: continue  # wrong association / false positive
                rows.append((p, cam, r["family"], rob, r["tag_id"], float(r["side_px"]), np.linalg.norm(t) / np.linalg.norm(pw)))
rows = np.array(rows, dtype=object)
def q(a): a = np.asarray(a, float); return np.median(a), np.percentile(a, 25), np.percentile(a, 75), len(a)
print("implied size = lab print size / median(IPPE range / stereo range); IQR from the ratio's quartiles\n")
for fam in ("tag16h5", "tag25h9"):
    m = rows[:, 2] == fam
    med, lo, hi, n = q(rows[m, 6])
    print(f"{fam}: ALL  n={n:5d}  ratio {med:.3f} [{lo:.3f}-{hi:.3f}]  -> {LAB[fam]/med:.1f} mm [{LAB[fam]/hi:.1f}-{LAB[fam]/lo:.1f}]")
    for rob in sorted(set(rows[m, 3])):
        mm = m & (rows[:, 3] == rob)
        if mm.sum() < 8: continue
        med, lo, hi, n = q(rows[mm, 6])
        per_p = " ".join(f"p{pp:02d}:{np.sum(mm & (rows[:,0]==pp))}" for pp in sorted(set(rows[mm, 0])))
        print(f"   {rob:16s} n={n:5d}  ratio {med:.3f} [{lo:.3f}-{hi:.3f}]  -> {LAB[fam]/med:5.1f} mm [{LAB[fam]/hi:.1f}-{LAB[fam]/lo:.1f}]   ({per_p})")
        if fam == "tag16h5":
            for tid in sorted(set(rows[mm, 4]), key=int):
                mt = mm & (rows[:, 4] == tid)
                if mt.sum() >= 8:
                    med, lo, hi, n = q(rows[mt, 6]); print(f"        tag16h5:{tid:3s} n={n:4d} -> {LAB[fam]/med:5.1f} mm [{LAB[fam]/hi:.1f}-{LAB[fam]/lo:.1f}]")
