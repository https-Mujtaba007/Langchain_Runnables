from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence ,RunnableParallel,RunnablePassthrough,RunnableLambda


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

parser = StrOutputParser()
 
joke_gen_chain = RunnableSequence(prompt,model,parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'count_words': RunnableLambda(lambda x:len(x.split()))
})

final_chain= RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':'Cricket'})
print(result)