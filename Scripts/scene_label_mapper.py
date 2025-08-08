import csv
def get_label_to_idx(csv_file):
    label_set = set()
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            _, _, label = row
            label_set.add(label.strip())
    label_list = sorted(list(label_set))
    return {label: idx for idx, label in enumerate(label_list)}

label_to_idx = get_label_to_idx("/Users/pzhang/DashcamAnomaly/Scripts/new_scene_labels.csv")
print(label_to_idx)