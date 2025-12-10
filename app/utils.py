import re

MAX_LENGTH = 40 

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub('\s+', ' ', text)
    text = text.strip()
    return '[start] ' + text + ' [end]'
