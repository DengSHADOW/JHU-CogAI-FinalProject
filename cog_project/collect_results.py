import json
import glob

conditions = [
    ("BigToM_bbfb_explicit", "Explicit", "off"),
    ("BigToM_bbfb_implicit", "Implicit", "off"),
    ("BigToM_bbfb_absent",   "Absent",   "off"),
    ("BigToM_bbfb_explicit", "Explicit", "v1"),
    ("BigToM_bbfb_implicit", "Implicit", "v1"),
    ("BigToM_bbfb_absent",   "Absent",   "v1"),
    ("BigToM_bbfb_explicit", "Explicit", "v2"),
    ("BigToM_bbfb_implicit", "Implicit", "v2"),
    ("BigToM_bbfb_absent",   "Absent",   "v2"),
]

print(f"{'Condition':<12} {'PAWM':<6} {'Correct':<8} {'Total':<8} {'Accuracy':<10}")
print("-" * 50)

for dataset, label, pawm in conditions:
    if pawm == "off":
        pattern = f"results/metrics/automated_{dataset}_*_back1_reduce1_seed42_metrics.json"
        files = [f for f in glob.glob(pattern) if "_pawm_" not in f]
    elif pawm == "v1":
        pattern = f"results/metrics/automated_{dataset}_*_pawm_back1_reduce1_seed42_metrics.json"
        files = [f for f in glob.glob(pattern) if "_pawm_v2_" not in f]
    else:  # v2
        pattern = f"results/metrics/automated_{dataset}_*_pawm_v2_back1_reduce1_seed42_metrics.json"
        files = glob.glob(pattern)

    correct = sum(1 for f in files if json.load(open(f)).get('Correctness'))
    total = len(files)
    acc = correct / total * 100 if total > 0 else 0

    print(f"{label:<12} {pawm:<6} {correct:<8} {total:<8} {acc:.1f}%")