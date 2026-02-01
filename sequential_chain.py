from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()  # Load environment variables from .env file

llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2", task="text-generation")
model = ChatHuggingFace(llm=llm)  # Initialize the HuggingFace Chat Model.

prompt1 = PromptTemplate(
    input_variables=["topic"],
    template="Generate adetailed report on : {topic}",
)

prompt2 = PromptTemplate(
    input_variables=["text"],
    template="Generate a 5 pointer summary from the following text \n {text}",
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser  # Create a simple chain by connecting the model, prompt, and parser.

result = chain.invoke({"topic": "space exploration"})  # Invoke the chain with a specific topic.
print(result)  # Print the generated facts.

chain.get_graph().print_ascii()  # Visualize the chain structure.