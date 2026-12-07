from models import llm
from langchain_core.tools import tool, InjectedToolArg
from langchain_core.messages import HumanMessage
import requests
from typing import Annotated
import json; 
from langchain_core.output_parsers import StrOutputParser

#create a tool
@tool
def get_conversion_rate(base_currency: str, target_currency: str) -> dict:
    """Get the conversion rate from base_currency to target_currency."""
    url = f"https://v6.exchangerate-api.com/v6/9284d69a6a4ad463159e60f0/pair/{base_currency}/{target_currency}"
    
    response = requests.get(url)
    return response.json()

# conversion_rate = get_conversion_rate.invoke({'base_currency': 'USD', 'target_currency': 'EUR'})

@tool
def convert_price(amount: int, conversion_rate: Annotated[float, InjectedToolArg]) -> float:
    """ Convert an amount of money into the target currency."""
    return amount * conversion_rate

# converted_price = convert_price.invoke({'amount': 100, 'conversion_rate': conversion_rate['conversion_rate']})

#binding
with_llm = llm.bind_tools([get_conversion_rate, convert_price])

message = [HumanMessage("Get the conversion rate from EUR to INR, and convert 100 EUR to INR.")]
ai_message = with_llm.invoke(message)
message.append(ai_message)

for tool_Calls in ai_message.tool_calls:
    if tool_Calls['name'] == "get_conversion_rate":
        message1 = get_conversion_rate.invoke(tool_Calls)
        message.append(message1)
        conversion_rate = json.loads(message1.content)['conversion_rate']
    if tool_Calls['name'] == "convert_price":
        tool_Calls['args']['conversion_rate'] = conversion_rate
        message2 = convert_price.invoke(tool_Calls)
        message.append(message2)
    

llm_output = with_llm.invoke(message)
print(llm_output.text)
        