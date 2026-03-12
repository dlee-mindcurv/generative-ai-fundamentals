# Rubric
Use this project rubric to understand and assess the project criteria.

## Prepare the Foundation Model

Criteria:	
Load a pretrained HF model

Submission Requirements:
Includes the relevant imports and loads a pretrained Hugging Face model that can be used for sequence classification

Criteria:
Load and preprocess a dataset

Submission Requirements:
Includes the relevant imports and loads a Hugging Face dataset that can be used for sequence classification. Then includes relevant imports and loads a Hugging Face tokenizer that can be used to prepare the dataset.
A subset of the full dataset may be used to reduce computational resources needed.

Criteria:
Evaluate the pretrained model
Submission Requirements:
At least one classification metric is calculated using the dataset and pretrained model

## Perform Lightweight Fine-Tuning
Criteria:	
Create a PEFT model
Submission Requirements:
Includes the relevant imports, initializes a Hugging Face PEFT config, and creates a PEFT model using that config

Criteria:
Train the PEFT model
Submission Requirements:
The model is trained for at least one epoch using the PEFT model and dataset

Criteria:
Save the PEFT model
Submission Requirements:
Fine-tuned parameters are saved to a separate directory. The saved weights directory should be in the same home directory as the notebook file.

## Perform Inference Using the Fine-Tuned Model
Criteria:	
Load the saved PEFT model
Submission Requirements:
Includes the relevant imports then loads the saved PEFT model

Criteria:
Evaluate the fine-tuned model
Submission Requirements:
Repeats the earlier evaluation process (same metric(s) and dataset) to compare the fine-tuned version to the original version of the model

Suggestions to Make Your Project Stand Out:
1. Try using the bitsandbytes package (installed in the workspace) to combine quantization and LoRA. This is also known as QLoRA
2. Try training the model using different PEFT configurations and compare the results