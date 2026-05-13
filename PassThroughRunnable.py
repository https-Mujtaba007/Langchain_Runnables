from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence ,RunnableParallel,RunnablePassthrough


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text generation"
)
model= ChatHuggingFace(llm=llm)

prompt= PromptTemplate(
    template='write a funny joke about {topic} ',
    input_variables={'topic'}
)

prompt2= PromptTemplate(
    template= 'explain the funny joke  {text}',
    input_variables= ['text']
)
parser = StrOutputParser()
 
joke_gen_chain = RunnableSequence(prompt,model,parser)

parallel_chain =  RunnableParallel({
    'joke': RunnablePassthrough(),
    'explaination': RunnableSequence(prompt2,model,parser)
})

final_chain = RunnableSequence(joke_gen_chain,parallel_chain)

print(final_chain.invoke({'topic':'cricket'}))