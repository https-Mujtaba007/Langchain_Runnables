# LCEL stands for lamngchain expression language ,it replace runnableSequence with pipe operator | 

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch,RunnablePassthrough


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text generation"
)
model= ChatHuggingFace(llm=llm)

parser = StrOutputParser()

prompt1= PromptTemplate(
    template= 'write a detailed report on {topic}',
    input_variables=['topic']
)

prompt2= PromptTemplate(
    template= 'summarize the following text into 50 words\n {text}',
    input_variables= ['text']
)

report_gen = prompt1 | model | parser

branch_chain = RunnableBranch(
    (lambda x:len(x.split())>300 , prompt2 | model | parser),
    RunnablePassthrough()
)

final = report_gen | branch_chain
result = final.invoke({'topic':'Population in pakistan'})
print(result)