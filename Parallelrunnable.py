from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence ,RunnableParallel

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text generation"
)
model= ChatHuggingFace(llm=llm)

prompt1= PromptTemplate(
    template= 'Make a tweet about {topic}',
    input_variables= ['topic']
)

prompt2 = PromptTemplate(
    template= 'Make a linkedin post about {topic}',
    input_variables= ['topic']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'Tweet': RunnableSequence(prompt1,model,parser),
    'linkedin' : RunnableSequence(prompt2,model,parser)
})

result =parallel_chain.invoke({'topic':'Ai'})
print(result)