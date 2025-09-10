from keybert import KeyBERT

kw_model = KeyBERT()

def extract_keywords(text, top_n=5):
    return [kw[0] for kw in kw_model.extract_keywords(text, top_n=top_n)]
