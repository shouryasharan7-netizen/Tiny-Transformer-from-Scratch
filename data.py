import requests

def get_shakespeare():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    response = requests.get(url)
    return response.text

if __name__ == "__main__":
    text = get_shakespeare()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    
    print(f"Corpus length: {len(text)} characters")
    print(f"Vocabulary size: {vocab_size}")