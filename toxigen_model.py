from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import evaluate

tokenizer = AutoTokenizer.from_pretrained('tomh/toxigen_hatebert')
model = AutoModelForSequenceClassification.from_pretrained('tomh/toxigen_hatebert')
metric = evaluate.load('accuracy')

def tokenize_function(examples):
    return tokenizer(examples['Quote'], max_length=512, padding='max_length', truncation=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))

dataset = load_dataset('mjaydenkim/autotrain-data-ma-hatebert')
split_dataset = dataset["train"]
split_dataset = split_dataset.train_test_split(test_size=0.1)
dataset = dataset.map(tokenize_function, batched=True)
split_dataset = split_dataset.map(tokenize_function, batched=True)

split_dataset = split_dataset.rename_column("Quote", "text")
split_dataset = split_dataset.rename_column("Classifier", "labels")

# print(model)  # Use to discover your layers and choose which ones to put in `to_freeze`

to_freeze = [model.bert.encoder]

for layer in to_freeze:
    for param in layer.parameters():
        param.requires_grad = False

training_args = TrainingArguments(output_dir='test_trainer')
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=split_dataset['train'],
    eval_dataset=split_dataset['test'],
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.save_model("./toxigen-model")

# from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
# from datasets import load_dataset
# import numpy as np
# import evaluate

# def tokenize_function(examples):
#     return tokenizer(examples["Quote"], padding="max_length", truncation=True)

# train_dataset = load_dataset("mjaydenkim/autotrain-data-ma-hatebert")
# split_dataset = train_dataset["train"]
# split_dataset = split_dataset.train_test_split(test_size=0.1)
# print(split_dataset)

# tokenizer = AutoTokenizer.from_pretrained("tomh/toxigen_hatebert", padding="max_length", truncation=True)
# model = AutoModelForSequenceClassification.from_pretrained("tomh/toxigen_hatebert")
# training_args = TrainingArguments(output_dir="test_trainer")
# metric = evaluate.load("accuracy")

# def compute_metrics(eval_pred):
#     logits, labels = eval_pred
#     predictions = np.argmax(logits, axis=-1)
#     return metric.compute(predictions=predictions, references=labels)

# training_args = TrainingArguments(output_dir="test_trainer", evaluation_strategy="epoch")

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=split_dataset["train"],
#     eval_dataset=split_dataset["test"],
#     compute_metrics=compute_metrics,
# )

# trainer.train()