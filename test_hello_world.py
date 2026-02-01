# Use case
# User will provide a text like Linear regression.
# We will take the text generate notes and then quiz. 
# Then we combile both to make a chain.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
# microsoft/Phi-3.5-mini-instruct
#meta-llama/Meta-Llama-3-8B-Instruct 
#Qwen/Qwen2.5-Coder-7B-Instruct
#HuggingFaceH4/zephyr-7b-beta
#Qwen/Qwen2.5-Coder-7B-Instruct
llm = HuggingFaceEndpoint(repo_id="HuggingFaceH4/zephyr-7b-beta", task="text-generation")
model = ChatHuggingFace(llm=llm)  # Initialize the HuggingFace Chat Model.

r = model.invoke("What is the capital of India ?")
print(r.content)  # Print the generated facts.