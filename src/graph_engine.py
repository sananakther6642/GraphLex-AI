import ollama

def graph_lex_router(user_query):
    # We use the 14B model here because it's better at understanding 
    # the relationship between concepts.
    system_instruction = """
    You are the Router for GraphLex AI. 
    Your goal is to identify the main ENTITIES in the user query.
    Output ONLY a comma-separated list of nouns.
    """
    
    response = ollama.generate(
        model='qwen2.5:14b-instruct-q4_K_M',
        system=system_instruction,
        prompt=user_query
    )
    
    entities = [e.strip() for e in response['response'].split(',')]
    return entities

# TEST:
# query = "What are the penalties for Sanan under the Mercedes agreement?"
# print(graph_lex_router(query)) 
# Output: ['Sanan', 'penalties', 'Mercedes agreement']