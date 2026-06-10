from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

# OpenAI Model
model = ChatOpenAI(
    model="gpt-4.1-mini",  # or gpt-4.1, gpt-5-mini
    temperature=0
)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

# 2nd prompt -> summary
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text.\n{text}',
    input_variables=['text']
)

# Generate report
prompt1 = template1.invoke({'topic': 'black hole'})

result = model.invoke(prompt1)

# Generate summary
prompt2 = template2.invoke({'text': result.content})

result1 = model.invoke(prompt2)

print(result1.content)