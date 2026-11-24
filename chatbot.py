# Simple Rule-Based Chatbot using NLP techniques

import re

# Knowledge base: patterns and responses
knowledge_base = [
    (r'hello|hi|hey',               'Hello! How can I help you today?'),
    (r'how are you',                 'I am doing great, thank you for asking!'),
    (r'what is your name',           'I am an AI Chatbot built for the AI lab practical.'),
    (r'what is artificial intelligence', 'Artificial Intelligence is the simulation of human intelligence by machines.'),
    (r'what is machine learning',    'Machine Learning is a subset of AI where machines learn from data.'),
    (r'what is deep learning',       'Deep Learning uses neural networks with many layers to learn from data.'),
    (r'what is python',              'Python is a popular programming language used in AI, ML, and data science.'),
    (r'tell me a joke',              'Why do programmers prefer dark mode? Because light attracts bugs!'),
    (r'bye|goodbye|exit',            'Goodbye! Have a great day!'),
    (r'thank you|thanks',            'You are welcome!'),
    (r'help',                        'I can answer questions about AI, ML, and general topics. Try asking me something!'),
]

def get_response(user_input):
    user_input = user_input.lower().strip()
    for pattern, response in knowledge_base:
        if re.search(pattern, user_input):
            return response
    return "I am not sure about that. Could you ask something else?"

def chatbot():
    print("Simple AI Chatbot")
    print("==================")
    print("Type 'bye' to exit.\n")

    # Automated conversation for practical demo
    test_inputs = [
        "hello",
        "what is your name",
        "what is artificial intelligence",
        "what is machine learning",
        "tell me a joke",
        "thank you",
        "bye"
    ]

    for user_input in test_inputs:
        print(f"You : {user_input}")
        response = get_response(user_input)
        print(f"Bot : {response}\n")

chatbot()
