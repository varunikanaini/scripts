import json
import csv

# Read JSON data from file
with open('ZD_qat_12082025_local.json', 'r') as json_file:
    json_data = json.load(json_file)

# Define CSV headers
headers = ["index", "correct_answer", "predicted_answer", "is_correct"]

# Write to CSV file
with open("ZD_qat_12082025.csv", "w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=headers)
    writer.writeheader()
    for item in json_data:
        writer.writerow({
            "index": item["index"],
            "correct_answer": item["correct_answer"],
            "predicted_answer": item["predicted_answer"],
            "is_correct": item["is_correct"]
        })

print(f"CSV file {csvfile} has been created successfully.")