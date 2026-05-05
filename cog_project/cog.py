import csv

path = r"C:\Users\shado\Desktop\26spring\MSI\Project\AutoToM-main\benchmarks\full_data_formatted\BigToM_backward_belief_false_belief_stories.csv"

with open(path) as f:
    reader = csv.reader(f)
    rows = list(reader)[1:]

explicit_indices = [0, 3, 5, 7, 8, 9, 12, 14, 16, 17, 20, 22, 23, 25, 28, 29, 37, 42, 45, 46, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 72, 78, 79, 83, 87, 92, 93, 104, 107, 108, 109, 111, 112, 115, 123, 130, 146, 149, 153]  # 前50个

for i in explicit_indices[:3]:
    print(f"\n=== Index {i} ===")
    print("STORY:", rows[i][0])
    print("QUESTION:", rows[i][1])
    print("ANSWER:", rows[i][3])