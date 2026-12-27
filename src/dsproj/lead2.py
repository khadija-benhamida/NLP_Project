"""Part A trivial extractive system."""
def lead2(item):
    return " ".join(f"{speaker}: {text}" for speaker,text in item["turns"][:2])
