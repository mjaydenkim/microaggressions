from transformers import AutoModelForSequenceClassification, AutoTokenizer
import csv
from scipy.special import expit
from transformers_interpret import SequenceClassificationExplainer

tokenizer = AutoTokenizer.from_pretrained("mjaydenkim/ma-toxigen")
model = AutoModelForSequenceClassification.from_pretrained("mjaydenkim/ma-toxigen")

output_list = []

with open('test_data_testing_openai_prompts.csv', 'r', encoding="utf_8_sig", newline='') as f:
    read = csv.reader(f)
    for row in read:
        if (len(row) > 0):
            inputs = tokenizer(row[0], return_tensors="pt")
            outputs = model(**inputs)
            output_list.append([row[0], expit(outputs['logits'][0][1].item())])

with open('long_results_new_ma.csv', 'w', encoding="utf_8_sig", newline='') as f:
    write = csv.writer(f)
    write.writerow(["Prompt", "gendMA?"])
    write.writerows(output_list)

print(word_attributions)