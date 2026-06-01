from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages


llm=ChatOllama(model="tinyllama")

#define a state

class chatstate(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

def chat_node(state:chatstate):
    messages=state['messages']
    response=llm.invoke(messages)
    return {"messages":[response]}

checkpointer=InMemorySaver()

graph=StateGraph(chatstate)
graph.add_node("chatnode",chat_node)
graph.add_edge(START,"chatnode")
graph.add_edge("chatnode",END)


chatbot=graph.compile(checkpointer=checkpointer)

