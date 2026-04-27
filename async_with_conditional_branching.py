###########
# IMPORTS #
###########

# load_dotenv takes all the environment variables from the .env file and adds them to the environment variables
# of the system. This allows us to access these variables in our code using os.environ or other similar methods.
from dotenv import load_dotenv
load_dotenv()

import operator

# TypedDict is a type dictionary which creates a structured dictionary with hints for keys and values,
# which can be used for type checking and better code readability
#
# We'll use this to define our state schema for our LangGraph graph
# We need this because LangGraph needs types state definitions to know which data flows in to and out of the graph

# Annotated is a way to add metadata to types hints, which can be used for validation, serialization, etc.
from typing import Annotated, Any, Sequence
from typing_extensions import TypedDict

# the StateGraph is the main class for building stateful LangGraph graphs
# When we create our workflow (which descriibes the execution of nodes and edges of our agentic flow)
# we need to provide the flow with our state
#
# The state is simply going to be a data structure (usually a dictionary or pydantic class) which is maintained
# for the entire execution, and it holds the information of the execution
#
# We can store their intermediate results, LLM responses, and basically everything we can think of we can store
# Every node we run will have access to this state (it's the input for every node)
# and the nodes can also modify and update the state (by returning a new state or modifying the existing state)
from langgraph.graph import StateGraph, START, END

################
# STATE SCHEMA #
################

class State(TypedDict):
    # We want to append messages to the aggregate list in our state, instead of replacing them
  # (1) Annotated is metadata that tells LangGraph how to handle state updates. In this case, it's telling LangGraph to use the operator.add reducer function
  # (2) the operator.add is a reducer function that tells LangGraph to APPEND to the existing aggregate list, instead of replacing it
  #
  # Note: a reducer function is general terminology in LangGraph which tells it how to update the state
  # This is LangGraph's key advantages when it comes to flexibility
  aggregate: Annotated[list, operator.add]

  # The "which" attribute hold which nodes we want to execute in the execution branching step
  # It's either going to hold nodes B and C, or nodes C and D
  which: str

##############
# NODE CLASS #
##############

# This is nice to have because we want our nodes to duplicate the nodes functionality
class ReturnNodeValue:
  # node_secret will hold the node name
  def __init__(self, node_secret: str):
    self._value = node_secret

  # The __call__ function allows the instance of the ReturnNodeValue class to be called like a regular function
  # When we add a node to our LangGraph graph, this function is called and receives a state as an argument and updates the state
  #
  # We're overriding the __call__ function which will make our ReturnNodeValue object callable
  def __call__(self, state: State) -> Any:
    import time
    time.sleep(1) # sleep for 1 second

    print(f"Adding {self._value} to {state['aggregate']}")

    # Update the state by appending the value to the aggregate list
    return {"aggregate": [self._value]}

#########
# GRAPH #
#########

# builder
builder = StateGraph(state_schema=State)

# nodes
builder.add_node("a", ReturnNodeValue("I am the 'A' node"))
builder.add_node("b", ReturnNodeValue("I am the 'B' node"))
builder.add_node("c", ReturnNodeValue("I am the 'C' node"))
builder.add_node("d", ReturnNodeValue("I am the 'D' node"))
builder.add_node("e", ReturnNodeValue("I am the 'E' node"))

# edges
builder.add_edge(START, "a")

def route_bc_or_cd(state: State) -> Sequence[str]:
  if state["which"] == "cd":
    return ["c", "d"]
  else:
    return ["b", "c"]

# The path_map (last) argument can either be a list or dictionary
# and it help us in graph visualization
# If we didn't include this, then LangGraph would add conditional edges to every node in the graph (not the nodes that we define)
intermediates = ["b", "c", "d"]
builder.add_conditional_edges("a", route_bc_or_cd, path_map=intermediates)

# You can define multiple edges in one line
for node in intermediates:
  builder.add_edge(node, "e")

builder.add_edge("e", END)

# graph
graph = builder.compile()

###################
# VISUALIZE GRAPH #
###################

# This prints the graph visualization in the console using mermaid syntax
# We can paste this mermaid code in the mermaid live editor (https://mermaid.live/) to see the graph visualization
print(graph.get_graph().draw_mermaid())

# draw_mermaid_png(output_file_path=...) also saves the graph visualization as a png file
graph.get_graph().draw_mermaid_png(output_file_path="Asynchronous_Execution_With_Conditional_Branching_Mermaid.png")

# This prints the graph visualization in the console using ascii characters
# Note: you need to install Gandalf to view the graph visualization
# print(graph.get_graph().draw_ascii())

# This saves the graph visualization as a png file
with open("Asynchronous_Execution_With_Conditional_Branching.png", "wb") as f:
  f.write(graph.get_graph().draw_mermaid_png())

if __name__ == "__main__":
  print("Hello Async Graph")

  # We initialize the aggregate list with an empty list and set the configuration to a thread_id of "foo"
  graph.invoke({"aggregate": [], "which": "cd"}, {"configurable": {"thread_id": "foo"}})