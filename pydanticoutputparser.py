from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# Define OpenAI Model
model = ChatOpenAI(
    model="gpt-4.1-mini",  # or "gpt-4.1", "gpt-5-mini" if available to your account
    temperature=0
)

# Pydantic Schema
class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="Name of the city the person belongs to")

# Output Parser
parser = PydanticOutputParser(pydantic_object=Person)

# Prompt Template
template = PromptTemplate(
    template="""
Generate the name, age and city of a fictional {place} person.

{format_instruction}
""",
    input_variables=["place"],
    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)

# Chain
chain = template | model | parser

# Invoke
final_result = chain.invoke({"place": "sri lankan"})

print(final_result)