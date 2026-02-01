#Command to create env
python3 -m venv venv

#Command to activate python env
source venv/bin/activate
source venv-py3.11/bin/activate

#Installing lib in venv by reading a txt file
pip install -r requirements.txt

#Pip latest version upgrade command
python3 -m pip install --upgrade pip

# Huggingface free models.

| Use Case     | Best Model                  |
| ------------ | --------------------------- |
| General Chat | `Meta-Llama-3-8B-Instruct`  |
| Fast + Cheap | `Phi-3.5-mini-instruct`     |
| Coding       | `Qwen2.5-Coder-7B-Instruct` |
| Reasoning    | `Mistral-7B-Instruct-v0.2`  |

- microsoft/Phi-3.5-mini-instruct
- meta-llama/Meta-Llama-3-8B-Instruct
- Qwen/Qwen2.5-Coder-7B-Instruct
- HuggingFaceH4/zephyr-7b-beta
- Qwen/Qwen2.5-Coder-7B-Instruct
