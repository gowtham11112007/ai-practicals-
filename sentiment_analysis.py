# Sentiment Analysis using simple NLP (without external libraries)
# Uses a bag-of-words approach with positive/negative word lists

positive_words = [
    'good', 'great', 'excellent', 'awesome', 'fantastic', 'love',
    'best', 'happy', 'wonderful', 'amazing', 'nice', 'brilliant',
    'superb', 'perfect', 'like', 'enjoy', 'pleasant', 'beautiful'
]

negative_words = [
    'bad', 'terrible', 'horrible', 'worst', 'hate', 'awful',
    'poor', 'sad', 'ugly', 'disgusting', 'boring', 'waste',
    'dreadful', 'disappoint', 'dislike', 'pathetic', 'useless', 'annoying'
]

def preprocess(text):
    # Convert to lowercase and remove punctuation
    text = text.lower()
    cleaned = ''
    for ch in text:
        if ch.isalpha() or ch == ' ':
            cleaned += ch
    return cleaned.split()

def analyze_sentiment(text):
    words = preprocess(text)
    pos_score = sum(1 for w in words if w in positive_words)
    neg_score = sum(1 for w in words if w in negative_words)

    if pos_score > neg_score:
        return 'Positive', pos_score, neg_score
    elif neg_score > pos_score:
        return 'Negative', pos_score, neg_score
    else:
        return 'Neutral', pos_score, neg_score

# Sample reviews to analyze
reviews = [
    "This movie is absolutely fantastic and wonderful!",
    "The product is terrible and a complete waste of money.",
    "It was okay, nothing great but not bad either.",
    "I love this app, it is amazing and perfect.",
    "Horrible experience, the worst service I have ever seen.",
    "The food was nice and the place was beautiful.",
]

print("Sentiment Analysis using NLP")
print("==============================")
for review in reviews:
    sentiment, pos, neg = analyze_sentiment(review)
    print(f"\nReview : {review}")
    print(f"  Positive words: {pos} | Negative words: {neg} | Sentiment: {sentiment}")
