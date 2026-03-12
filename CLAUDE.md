roject Introduction
Lightweight fine-tuning is one of the most important techniques for adapting foundation models, because it allows you to modify foundation models for your needs without needing substantial computational resources.

In this project, you will apply parameter-efficient fine-tuning using the Hugging Face peft library.

Project Summary
In this project, you will bring together all of the essential components of a PyTorch + Hugging Face training and inference process. Specifically, you will:

Load a pre-trained model and evaluate its performance
Perform parameter-efficient fine tuning using the pre-trained model
Perform inference using the fine-tuned model and compare its performance to the original model

Key Concepts
Hugging Face PEFT allows you to fine-tune a model without having to fine-tune all of its parameters.

Training a model using Hugging Face PEFT requires two additional steps beyond traditional fine-tuning:

Creating a PEFT config
Converting the model into a PEFT model using the PEFT config
Inference using a PEFT model is almost identical to inference using a non-PEFT model. The only difference is that it must be loaded as a PEFT model.

Training with PEFT
Creating a PEFT Config
The PEFT config specifies the adapter configuration for your parameter-efficient fine-tuning process. The base class for this is a PeftConfig, but this example will use a LoraConfig, the subclass used for low rank adaptation (LoRA).

A LoRA config can be instantiated like this:

from peft import LoraConfig
config = LoraConfig()
Look at the LoRA adapter documentation for additional hyperparameters that can be specified by passing arguments to LoraConfig(). Hugging Face LoRA conceptual guide(opens in a new tab) also contains additional explanations.

Converting a Transformers Model into a PEFT Model
Once you have a PEFT config object, you can load a Hugging Face transformers model as a PEFT model by first loading the pre-trained model as usual (here we load GPT-2):

from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("gpt2")
Then using get_peft_model() to get a trainable PEFT model (using the LoRA config instantiated previously):

from peft import get_peft_model
lora_model = get_peft_model(model, config)
Training with a PEFT Model
After calling get_peft_model(), you can then use the resulting lora_model in a training process of your choice (PyTorch training loop or Hugging Face Trainer).

Checking Trainable Parameters of a PEFT Model
A helpful way to check the number of trainable parameters with the current config is the print_trainable_parameters() method:

lora_model.print_trainable_parameters()
Which prints an output like this:

trainable params: 294,912 || all params: 124,734,720 || trainable%: 0.23643136409814364

Saving a Trained PEFT Model
Once a PEFT model has been trained, the standard Hugging Face save_pretrained() method can be used to save the weights locally. For example:

lora_model.save_pretrained("gpt-lora")
Note that this only saves the adapter weights and not the weights of the original Transformers model. Thus the size of the files created will be much smaller than you might expect.

Inference with PEFT
Loading a Saved PEFT Model
Because you have only saved the adapter weights and not the full model weights, you can't use from_pretrained() with the regular Transformers class (e.g., AutoModelForCausalLM). Instead, you need to use the PEFT version (e.g., AutoPeftModelForCausalLM). For example:

from peft import AutoPeftModelForCausalLM
lora_model = AutoPeftModelForCausalLM.from_pretrained("gpt-lora")
After completing this step, you can proceed to use the model for inference.

Generating Text from a PEFT Model
You may see examples from regular Transformer models where the input IDs are passed in as a positional argument (e.g., model.generate(input_ids)). For a PEFT model, they must be passed in as a keyword argument (e.g., model.generate(input_ids=input_ids)). For example:

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
inputs = tokenizer("Hello, my name is ", return_tensors="pt")
outputs = model.generate(input_ids=inputs["input_ids"], max_new_tokens=10)
print(tokenizer.batch_decode(outputs))


General Questions
1. What is the goal of this project?
   The project focuses on applying parameter-efficient fine-tuning (PEFT) to pre-trained models using the Hugging Face peft library. Participants will:

Load and evaluate a pre-trained model
Apply PEFT to fine-tune the model efficiently
Perform inference and compare performance before and after fine-tuning
2. What PEFT technique should I use?
   The course covers LoRA (Low-Rank Adaptation), and we recommend using it unless you have experience with other techniques. LoRA is compatible with most models at this time.

3. Which model should I choose?
   The model must be compatible with sequence classification.
   If unsure, we recommend using GPT-2, as it is lightweight and works well with LoRA.
   Using a very large or newer model might cause unexpected errors.
4. What dataset should I use?
   Your dataset must be from the Hugging Face datasets library and must match the text classification task. You can explore available datasets here(opens in a new tab).

Troubleshooting Common Issues
5. Why does my saved LoRA model evaluate differently after reloading?
   Issue: After saving a LoRA model using save_pretrained and reloading it with AutoPeftModelForCausalLM, the evaluation results are different from before the save.

Solution: Ensure that:

You correctly save both the PEFT adapter and the base model.
When reloading, you properly merge the adapter back into the base model before evaluating.
Steps to correctly save and reload:

peft_model.save_pretrained("my_model")  # Save the model

# Reloading the model
from peft import AutoPeftModelForCausalLM
reloaded_model = AutoPeftModelForCausalLM.from_pretrained("my_model")
If the issue persists, check the Knowledge Hub(opens in a new tab) for additional guidance.

6. I encountered an error with get_peft_model(base_model, dora_config).
   Issue: Bug when running model = get_peft_model(base_model, dora_config).

Solution:

If you are using GPT-2 as recommended, this error should not occur.
If using a newer or different model, ensure it is compatible with LoRA.
Some newer models may not fully support PEFT methods yet, leading to compatibility issues.
To avoid problems, stick to GPT-2 or another model explicitly mentioned as compatible in the Hugging Face PEFT documentation.

7. My model's performance does not improve after fine-tuning.
   Issue: The fine-tuned model does not perform significantly better than the base model.

Solution:

Ensure your dataset is appropriate for the task and large enough to learn meaningful patterns.
Try adjusting hyperparameters such as:
Learning rate: Start with 2e-5 and adjust.
Batch size: Ensure it is not too small or too large.
Number of epochs: Try increasing to at least 3 if the dataset allows.
Consider checking logs and loss curves to ensure proper convergence.
8. The model runs out of memory (OOM error) during fine-tuning.
   Issue: Running out of memory, especially on limited hardware like Udacity Workspace.

Solution:

Use a smaller model (e.g., GPT-2 instead of larger models like GPT-3 or BERT-Large).
Reduce batch size (e.g., set per_device_train_batch_size=1).
Enable gradient checkpointing to reduce memory usage:
base_model.gradient_checkpointing_enable()
If using LoRA, ensure only a subset of layers is being fine-tuned.
9. How do I compare the original and fine-tuned models effectively?
   Issue: Not sure how to evaluate and compare model performance.

Solution:

Use the Hugging Face Trainer and evaluate method.
Save evaluation results of both models and compare key metrics (e.g., accuracy, F1-score).
Example code:
original_performance = trainer.evaluate()
fine_tuned_performance = fine_tuned_trainer.evaluate()
print("Original Model:", original_performance)
print("Fine-Tuned Model:", fine_tuned_performance)
10. Which files should I include when submitting my project?
    Issue: The project instructions mention including the notebook and saved weights, but I’m unsure which files are the saved weights.

Solution:

If you used save_pretrained, the saved weights will typically be in a directory (e.g., my_model/) containing files like:
pytorch_model.bin (model weights)
config.json (model configuration)
adapter_config.json (for PEFT models)
If your model is stored as a .zip file, ensure it includes both the notebook and the folder with these weight files.
If unsure, check the directory where you saved the model using os.listdir("my_model/").
11. How can I prevent the workspace from crashing due to large files?
    Issue: If the total file size in /workspace exceeds 1GB, the workspace may crash and fail to reload. This issue is often caused by large model weight files or intermediate checkpoint files generated automatically during training.

Solution:

1. Move model checkpoint files to another location
   Instead of saving checkpoints in /workspace, store them in a temporary directory like /tmp. For example,

import torch
torch.save(model.state_dict(), "/tmp/my_model_checkpoint.pth")
2. Limit the number of saved checkpoints
   By default, PyTorch’s torch.save() function saves a new checkpoint every time, quickly consuming storage. You can limit the number of saved checkpoints by maintaining only the latest ones. For example,

import os
import torch

checkpoint_dir = "/workspace/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# Save checkpoint
checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_latest.pth")
torch.save(model.state_dict(), checkpoint_path)

# Keep only the last 3 checkpoints
checkpoints = sorted(os.listdir(checkpoint_dir), reverse=True)
if len(checkpoints) > 3:
os.remove(os.path.join(checkpoint_dir, checkpoints[-1]))  # Delete the oldest checkpoint
3. Automatically delete unnecessary files after training
   If you no longer need old checkpoints, delete them after training to free up space. For example,

import os
file_path = "/workspace/old_checkpoint.pth"
if os.path.exists(file_path):
os.remove(file_path)  # Delete file to free up space
