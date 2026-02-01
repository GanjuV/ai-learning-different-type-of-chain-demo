# Use case
# Get feedbacl from user, analyre and respond accordingly.
# If positive, thank user. If negative, apologize and ask for improvement suggestions.
# Agnent specific use case:
# If sentiment is positive, agent will respond with form to rate. 
# If negative, agent will respond with eamil to cutomer support.  

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()  # Load environment variables from .env file

llm = HuggingFaceEndpoint(repo_id="HuggingFaceH4/zephyr-7b-beta", task="text-generation")
model = ChatHuggingFace(llm=llm)  # Initialize the HuggingFace Chat Model.

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="Give the sentiment of the feedback")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    input_variables=["feedback"],
    template="Classify the sentiment of the following feedback into positive or negative \n: {feedback} \n {format_instructions}",
    partial_variables={"format_instructions": parser2.get_format_instructions()},
)

classifier_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    input_variables=["feedback"],
    template="Write a polite thank you response to the following positive feedback from a customer: {feedback}"
) 

prompt3 = PromptTemplate(
    input_variables=["feedback"],
    template="Write a polite thank you response to the following negative feedback from a customer: {feedback}"
) 

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt2 | model | parser), # Positive branch
    (lambda x: x.sentiment == "negative", prompt3 | model | parser), # Negative branch
    RunnableLambda(lambda x: "Could not determine sentiment.")  # Fallback case
)  

chain = classifier_chain | branch_chain

chain.invoke({"feedback": "The product meet my expectations and felt nicely executed."})
chain.get_graph().print_ascii()  # Visualize the chain structure.