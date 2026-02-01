# Use case
# User will provide a text like Linear regression.
# We will take the text generate notes and then quiz. 
# Then we combile both to make a chain.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain.schema.runnable import RunnableParallel
from langchain_core.runnables import RunnableParallel

load_dotenv()  # Load environment variables from .env file

llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2", task="text-generation")
model1 = ChatHuggingFace(llm=llm)  # Initialize the HuggingFace Chat Model.

llm = HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3-8B-Instruct", task="text-generation")
model2 = ChatHuggingFace(llm=llm)  # Initialize the HuggingFace Chat Model.

llm = HuggingFaceEndpoint(repo_id="HuggingFaceH4/zephyr-7b-beta", task="text-generation")
model3 = ChatHuggingFace(llm=llm)  # Initialize the HuggingFace Chat Model.


prompt1 = PromptTemplate(
    input_variables=["text"],
    template="Generate short and simple note for the following text : {text}",
)

prompt2 = PromptTemplate(
    input_variables=["text"],
    template="Generate a 5 short questions and answers for the following text \n {text}",
)

prompt3 = PromptTemplate(
    input_variables=["notes", "quiz"],
    template="Merge the provided {notes} and {quiz} into a single document",
)
parser = StrOutputParser()

parallel_chain = RunnableParallel({
  'notes': prompt1 | model1 | parser, 
  'quiz': prompt2 | model2 | parser})

merge_chain = prompt3 | model3 | parser

chain = parallel_chain | merge_chain

text = """Data Structures and Algorithms (DSA) form the foundation of efficient and scalable software development. A data structure is a way of organizing, storing, and managing data so that it can be accessed and modified efficiently. Common data structures include arrays, linked lists, stacks, queues, hash tables, trees, and graphs. Each data structure has unique strengths and weaknesses, making it suitable for specific types of problems.

Algorithms are step-by-step procedures or instructions designed to solve computational problems. They define how data is processed, transformed, and analyzed. Examples of algorithms include sorting algorithms like Quick Sort, Merge Sort, and Bubble Sort, as well as searching algorithms like Binary Search and Linear Search. Efficient algorithms are critical for improving performance, reducing time complexity, and optimizing resource usage.

Understanding time and space complexity using Big O notation helps developers evaluate algorithm efficiency. Choosing the right data structure and algorithm can significantly impact application performance, especially when handling large datasets. Advanced topics such as recursion, dynamic programming, greedy algorithms, and graph traversal techniques like Depth-First Search (DFS) and Breadth-First Search (BFS) enable developers to solve complex problems effectively. Mastery of DSA is essential for technical interviews, competitive programming, and building high-performance software systems."""
result = chain.invoke({"text": text})  # Invoke the chain with a specific topic.
print(result)  # Print the generated facts.

chain.get_graph().print_ascii()  # Visualize the chain structure.